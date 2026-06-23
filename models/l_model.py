"""
L_model v3: 心血管动力学 ODE
=============================
架构:
  PersonalEncoder (Age,BMI,Sex) → {HR₀,SV₀,SBP₀,DBP₀,Ns₀,Np₀}
  28 个群体共享增益 (nn.Parameter, log-space 存储):
    sv(13) + met(4) + bp(3) + neuro(8)
  ODE 每步输出: HR,CO,SV,MET,BP,Ns,Np,Rf,E,D,ΔE
"""
import torch, torch.nn as nn, numpy as np
from dataclasses import dataclass

@dataclass
class LModelConfig:
    dt: float = 0.1
    encoder_hidden: int = 8; encoder_latent: int = 6  # 微型 Encoder: 3→8→6
    # bp (固定)
    k_map: float = 1.0; k_pp: float = 0.5; e_bp_thr: float = 0.0; e_bp_sat: float = 1.0
    # sv (可学习)
    tau_rec: float = 300.0; xi: float = 0.01; m: float = 1.0; k_con_s: float = 0.5
    a_act: float = 5.0; k_act_thr: float = 0.3
    k_pre: float = 0.3; k_aft: float = 0.3
    k_pd: float = 0.3; k_td: float = 0.1; k_ps: float = 0.2; k_pa: float = 0.2
    k_sv_amp: float = 0.5
    # met (可学习)
    E_min: float = 1.0; E_max: float = 15.0; k_E: float = 5.0; k_act_d: float = 0.4
    # neuro (固定, 保持活动响应)
    tau_s: float = 2.0; tau_p: float = 1.0
    k_s_dE: float = 0.2; k_p_dE: float = 0.2; k_s_bp: float = 0.05; k_p_bp: float = 0.05
    k_hr_s: float = 0.15; k_hr_p: float = 0.15
    # 个体化默认
    HR_0: float = 70.0; SV_0: float = 80.0; SBP_0: float = 120.0; DBP_0: float = 80.0
    N_s0: float = 0.0; N_p0: float = 0.0
    # 训练
    lambda_co: float = 1.0; lambda_sv: float = 1.0; lambda_hr: float = 1.0
    lambda_bp: float = 0.0; lambda_reg: float = 0.01


class PersonalEncoder(nn.Module):
    """微型: 3→8→6, 直接输出 6 个基线值, 无 SubjectEmbedding。"""
    def __init__(self, config: LModelConfig = None):
        super().__init__()
        c = config or LModelConfig()
        self.encoder = nn.Sequential(
            nn.Linear(3, c.encoder_hidden), nn.ReLU(),
            nn.Linear(c.encoder_hidden, c.encoder_latent))  # 3→8→6
    
    def forward(self, static, subject_idx=None):
        B = static.shape[0]
        z = self.encoder(static)  # (B, 6)
        # z[:,0]=HR₀_delta, z[:,1]=SV₀_delta, z[:,2]=SBP₀_delta, z[:,3]=DBP₀_delta, z[:,4]=Ns₀, z[:,5]=Np₀
        HR_0  = 40.0 + 80.0 * torch.sigmoid(z[:, 0])
        SV_0  = 30.0 + 120.0 * torch.sigmoid(z[:, 1])
        SBP_0 = 90.0 + 70.0 * torch.sigmoid(z[:, 2])
        DBP_0 = 50.0 + 50.0 * torch.sigmoid(z[:, 3])
        N_s0  = torch.tanh(z[:, 4])
        N_p0  = torch.tanh(z[:, 5])
        return {"HR_0":HR_0,"SV_0":SV_0,"CO_0":HR_0*SV_0/1000,
                "SBP_0":SBP_0,"DBP_0":DBP_0,"MAP_0":DBP_0+(SBP_0-DBP_0)/3,"PP_0":SBP_0-DBP_0,
                "N_s0":N_s0,"N_p0":N_p0,"T_0":60.0/HR_0}


class LModel(nn.Module):
    def __init__(self, config: LModelConfig = None):
        super().__init__(); self.cfg = config or LModelConfig()
        self.encoder = PersonalEncoder(self.cfg)
        self._init_params()
    
    def _init_params(self):
        c = self.cfg
        # 全部增益参数统一为 nn.Parameter
        all_gains = {
            # sv + met
            "tau_rec":c.tau_rec,"xi":c.xi,"k_con_s":c.k_con_s,
            "a_act":c.a_act,"k_pre":c.k_pre,"k_aft":c.k_aft,
            "k_pd":c.k_pd,"k_td":c.k_td,"k_ps":c.k_ps,"k_pa":c.k_pa,"k_sv_amp":c.k_sv_amp,
            "E_min":c.E_min,"E_max":c.E_max,"k_E":c.k_E,"k_act_d":c.k_act_d,
            # bp + neuro (原 register_buffer)
            "k_map":c.k_map,"k_pp":c.k_pp,"e_bp_sat":c.e_bp_sat,
            "tau_s":c.tau_s,"tau_p":c.tau_p,"k_s_dE":c.k_s_dE,"k_p_dE":c.k_p_dE,
            "k_s_bp":c.k_s_bp,"k_p_bp":c.k_p_bp,"k_hr_s":c.k_hr_s,"k_hr_p":c.k_hr_p,
        }
        for name, val in all_gains.items():
            setattr(self, f"g_{name}", nn.Parameter(torch.tensor(np.log(max(val,1e-6)))))
    
    # 提取模型中所有以 g_ 开头的参数，并对其取指数
    def _g(self):
        r = {}
        for n, p in self.named_parameters():
            if n.startswith('g_'): r[n[2:]] = p.exp()
        return r
    
    def forward(self, activity, demographics, t_span=None, dt=None, subject_idx=None, return_states=True):
        if dt is None: dt = self.cfg.dt
        if activity.dim()==1: activity=activity.unsqueeze(0)
        if demographics.dim()==1: demographics=demographics.unsqueeze(0)
        B,T_in=activity.shape; device=activity.device
        if t_span is not None:
            T=len(t:=torch.arange(t_span[0],t_span[1],dt,device=device))
            if T!=T_in: activity=self._resample(torch.linspace(t_span[0],t_span[1],T_in,device=device),activity,t)
        else: T=T_in
        
        bl=self.encoder(demographics)
        HR0,SV0,CO0=bl["HR_0"],bl["SV_0"],bl["CO_0"]
        S0,D0,M0,P0=bl["SBP_0"],bl["DBP_0"],bl["MAP_0"],bl["PP_0"]
        Ns0,Np0=bl["N_s0"],bl["N_p0"]; 
        g=self._g()
        
        Rf=torch.ones(B,device=device); Ns=Ns0.clone(); Np=Np0.clone()
        ubp=torch.zeros(B,device=device)
        def _t(): return torch.zeros(B,T,device=device)
        Ht,Ct,St,Mt=_t(),_t(),_t(),_t()
        SBt,DBt,MAt,PPt,Ut=_t(),_t(),_t(),_t(),_t()
        if return_states: Nst,Npt,Rft,Et,Dt,dEt=_t(),_t(),_t(),_t(),_t(),_t()
        
        for i in range(T):
            k=activity[:,i]
            HR=HR0*(1+g["k_hr_s"]*(Ns-Ns0)-g["k_hr_p"]*(Np-Np0)); HR=HR.clamp(20,250)
            # BP
            hd=(HR-HR0)/HR0.clamp(min=1)
            Sc=S0+40*hd; Dc=D0+10*hd; Mc=Dc+(Sc-Dc)/3; Pc=Sc-Dc
            eb=g["k_map"]*(Mc-M0)/M0+g["k_pp"]*(Pc-P0)/P0.clamp(min=1)
            ubp=torch.tanh(eb)
            # SV
            Sa=torch.sigmoid(g["a_act"]*(k-g.get("k_act_thr",0.3)))
            dRf=(1-Rf)/g["tau_rec"]-g["xi"]*Sa*(HR/HR0).pow(self.cfg.m)*Rf; Rf=Rf+dRf*dt; Rf=Rf.clamp(0,2)
            Pr=1+g["k_pd"]*(Dc-D0)/D0+g["k_td"]*(60/HR-60/HR0)/(60/HR0)
            Af=1+g["k_ps"]*(Sc-S0)/S0+g["k_pa"]*(Mc-M0)/M0
            Cn=1+g["k_con_s"]*(Ns-Ns0)
            SV=SV0*Rf*(1+g["k_pre"]*(Pr-1)-g["k_aft"]*(Af-1)+(Cn-1)); SV=SV.clamp(10,300)
            CO=HR*SV/1000
            # Met
            c=CO/CO0; E=g["E_min"]+(g["E_max"]-g["E_min"])*torch.sigmoid(g["k_E"]*(c-1))
            D0_r = g["E_min"] + 0.5*(g["E_max"]-g["E_min"]); D=D0_r*(1+g["k_act_d"]*k); dE=E-D
            # Neuro
            Nst_=Ns0-g["k_s_dE"]*dE-g["k_s_bp"]*ubp
            Npt_=Np0+g["k_p_dE"]*dE+g["k_p_bp"]*ubp
            Ns=Ns+(Nst_-Ns)/g["tau_s"]*dt; Np=Np+(Npt_-Np)/g["tau_p"]*dt
            Ns=Ns.clamp(-1,12); Np=Np.clamp(-3,5)
            # Record
            Ht[:,i]=HR;Ct[:,i]=CO;St[:,i]=SV;Mt[:,i]=D/D0_r
            SBt[:,i]=Sc;DBt[:,i]=Dc;MAt[:,i]=Mc;PPt[:,i]=Pc;Ut[:,i]=ubp
            if return_states: Nst[:,i]=Ns;Npt[:,i]=Np;Rft[:,i]=Rf;Et[:,i]=E;Dt[:,i]=D;dEt[:,i]=dE
        
        r={"HR":Ht,"CO":Ct,"SV":St,"MET":Mt,"SBP":SBt,"DBP":DBt,"MAP":MAt,"PP":PPt,"u_bp":Ut}
        if return_states: r.update({"N_s":Nst,"N_p":Npt,"R_f":Rft,"E":Et,"D":Dt,"DeltaE":dEt})
        return r

    @staticmethod
    def _resample(ts, ys, tt):
        """线性插值重采样: (B, Ts) @ ts → (B, Tt) @ tt"""
        B, Ts = ys.shape; Tt = len(tt)
        if Ts == 1:
            return ys.expand(B, Tt)
        d = ys.device
        ir = torch.searchsorted(ts, tt).clamp(1, Ts - 1); il = ir - 1
        dn = (ts[ir] - ts[il]).clamp(min=1e-10); wr = (tt - ts[il]) / dn
        return (1 - wr) * ys[:, il] + wr * ys[:, ir]
