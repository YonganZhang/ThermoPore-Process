"""All input q in mol/kg, p in bar, heats in kJ/mol. No fitted plant defaults."""
import numpy as np
from scipy.optimize import brentq
R=.008314462618
def equilibrium(a,b,h,T,Tref):
    a,b,h=[np.asarray(x,float) for x in (a,b,h)]
    if a.shape!=b.shape or h.shape!=a.shape or a.ndim!=2 or np.any(a<=0) or np.any(b<=0) or T<=0 or np.any(np.asarray(Tref)<=0):raise ValueError('invalid sites')
    bT=b*np.exp(h/R*(1/T-1/np.asarray(Tref).reshape(-1,1)))
    if bT.shape!=a.shape or not np.isfinite(a+bT+h).all() or np.any(bT<=0):raise ValueError('invalid T')
    return a,bT
def iast(a,b,y,P):
    """Solve sum_i y_i P / p_i^0(pi) = 1 in common reduced spreading pressure."""
    a,b,y=[np.asarray(x,dtype=float) for x in (a,b,y)]
    if a.ndim!=2 or b.shape!=a.shape or y.shape!=(len(a),) or not np.isfinite(a+b+y[:,None]+P).all() or np.any(y<0) or np.any(a<=0) or np.any(b<=0) or not np.isclose(y.sum(),1,atol=1e-10,rtol=0) or P<0:raise ValueError('invalid mixture')
    result=np.zeros_like(y)
    if P==0:return result
    keep=y>0;y=y[keep];a=a[keep];b=b[keep]
    if len(a)==1:
        result[keep]=np.sum(a*(b*P)/(1+b*P))
        return result
    lnb=np.log(b);A=a.sum(1)
    def invert(pi):
        # bracketing based on min/max affinity of each gas
        u=pi/A
        middle=u+np.log(-np.expm1(-u))
        vals=[]
        for j,m in enumerate(middle):
            def f(x):return np.dot(a[j],np.logaddexp(0.,lnb[j]+x))-pi
            vals.append(brentq(f,m-max(lnb[j])-1,m-min(lnb[j])+1,xtol=1.e-12))
        return np.array(vals)
    def balance(logpi):
        return np.logaddexp.reduce(np.log(y*P)-invert(np.exp(logpi)))
    pure=np.sum(a*np.log1p(b*P),1)
    root=brentq(balance,np.log(min(pure))-1,np.log(max(pure))+1,xtol=1e-12)
    lp=invert(np.exp(root))
    x=np.exp(np.log(y*P)-lp)
    qi=np.sum(a*np.exp(-np.logaddexp(0.,-lnb-lp[:,None])),1)
    if abs(sum(x)-1)>1.e-8 or np.any(qi<=0):raise ValueError('IAST closure')
    result[keep]=x/np.sum(x/qi)
    return result
def tea(*,installed_usd,annual_fixed_usd,annual_other_usd,discount,years,captured_t_y,kwh_t,usd_kwh):
    values=[installed_usd,annual_fixed_usd,annual_other_usd,discount,years,captured_t_y,kwh_t,usd_kwh]
    if not np.isfinite(values).all() or min(values)<0 or captured_t_y==0 or years==0:raise ValueError('invalid TEA basis')
    crf=discount/(-np.expm1(-years*np.log1p(discount))) if discount else 1/years
    capex=installed_usd*crf/captured_t_y
    opex=(annual_fixed_usd+annual_other_usd)/captured_t_y+kwh_t*usd_kwh
    return dict(capex_usd_t=capex,opex_usd_t=opex,total_usd_captured_t=capex+opex)
def power_ncac(lcoe_with,lcoe_without,net_t_mwh_with,net_t_mwh_without):
    # PrISMa Extended Data Table 2: power-sector avoided cost, separate denominator.
    delta=net_t_mwh_without-net_t_mwh_with
    if not np.isfinite([lcoe_with,lcoe_without,delta]).all() or delta<=0:raise ValueError('no net avoidance')
    return (lcoe_with-lcoe_without)/delta
