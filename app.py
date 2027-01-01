"""Streamlit interface for Quantum Delta Lab."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from physics.delta import exact_energy, exact_wavefunction, finite_jump, solve_well, trial_jump

st.set_page_config(page_title="Quantum Delta Lab", page_icon="⚛️", layout="wide")
st.title("Quantum Delta Lab")
st.caption("01 / The attractive Dirac delta • natural units (ℏ = 1)")
st.markdown("**A wavefunction can be continuous while its slope jumps.** Shrink a finite attractive well and watch the ground state acquire a kink.")
with st.sidebar:
    st.header("Controls")
    alpha = st.slider("Integrated attraction α", 0.5, 3., 1., 0.05)
    mass = st.slider("Particle mass m", 0.5, 2., 1., 0.05)
    epsilon = st.slider("Well half-width ε", 0.025, 1., 0.35, 0.025, format="%.3f")
    resolution = st.select_slider("Grid resolution (cells per ε)", [12, 18, 24, 36], 18)
    st.caption("The well depth is α/(2ε). Its signed area stays at −α; changing width does not change integrated attraction.")

@st.cache_data(show_spinner=False)
def cached_well(alpha, epsilon, mass, resolution):
    return solve_well(alpha, epsilon, mass, cells_per_half_width=resolution)

state = cached_well(alpha, epsilon, mass, resolution)
kappa = mass * alpha
exact = exact_energy(alpha, mass)
psi_exact = exact_wavefunction(state.x, alpha, mass)
a, b, jump, limit_jump = finite_jump(state, alpha, mass)
cols = st.columns(4)
cols[0].metric("Numerical E₀", f"{state.energy:.5f}")
cols[1].metric("Exact delta E₀", f"{exact:.5f}")
cols[2].metric("Relative energy error", f"{abs((state.energy-exact)/exact):.2%}")
cols[3].metric("Decay length 1/κ", f"{1/kappa:.3f}")
first, second, third = st.tabs(["01 · Smooth to singular", "02 · Boundary condition", "03 · Solve for energy"])

def layout(fig, height=450):
    fig.update_layout(height=height, margin=dict(l=15,r=15,t=30,b=20),
                      hovermode="x unified", legend=dict(orientation="h", y=1.08),
                      template="plotly_white")
    return fig

x = state.x
# Focus on the localization region, not the computational box.
span = min(state.box_half_width, max(4/kappa, 2*epsilon))
visible = np.abs(x) <= span
xp, yp, dp = x[visible], state.psi[visible], psi_exact[visible]
with first:
    st.subheader("The well narrows; the attraction stays constant.")
    f = make_subplots(rows=2, cols=1, shared_xaxes=True,
                      subplot_titles=("Potential V(x)", "Normalized ground-state wavefunctions"))
    f.add_trace(go.Scatter(x=[-span,-epsilon,-epsilon,epsilon,epsilon,span],
                           y=[0,0,-alpha/(2*epsilon),-alpha/(2*epsilon),0,0],
                           name="Finite well", line=dict(color="#b36b00", width=2),
                           fill="tozeroy"), row=1,col=1)
    f.add_trace(go.Scatter(x=xp,y=yp,name="Numerical ψε",line=dict(color="#007f83",width=3)),row=2,col=1)
    f.add_trace(go.Scatter(x=xp,y=dp,name="Exact delta ψ",line=dict(color="#5356b5",dash="dash",width=2)),row=2,col=1)
    f.update_xaxes(range=[-span,span],title_text="Position x",row=2,col=1)
    f.update_yaxes(title_text="V",row=1,col=1)
    f.update_yaxes(title_text="ψ",row=2,col=1)
    st.plotly_chart(layout(f,650),width='stretch')
    st.latex(r"V_\epsilon(x)=-\frac{\alpha}{2\epsilon}\mathbf{1}_{|x|<\epsilon},\qquad \int V_\epsilon(x)\,dx=-\alpha")
    st.write("Move ε towards zero. The smooth numerical curve converges to the exponential cusp. The graph does not plot the Dirac delta as an ordinary infinitely tall function.")
    st.caption(f"Numerical box: ±{state.box_half_width:.3f}; grid spacing Δx={state.dx:.5f}, {len(x):,} nodes. Cell averaging preserves the well area.")

with second:
    st.subheader("The wavefunction meets at x = 0. Its slopes don't.")
    f = make_subplots(rows=2,cols=1,shared_xaxes=True,
                      subplot_titles=("Wavefunctions near the boundary","First spatial derivative"))
    slopes = np.gradient(state.psi,state.dx,edge_order=2)
    f.add_trace(go.Scatter(x=xp,y=yp,name="Numerical ψε",line=dict(color="#007f83",width=3)),row=1,col=1)
    f.add_trace(go.Scatter(x=xp,y=dp,name="Exact ψ",line=dict(color="#5356b5",dash="dash")),row=1,col=1)
    f.add_trace(go.Scatter(x=xp,y=slopes[visible],name="Numerical ψε′",line=dict(color="#007f83",width=3)),row=2,col=1)
    # One-sided traces are separate: exact derivative is undefined at zero.
    for sign, label in [(-1,"Exact ψ′, left"),(1,"Exact ψ′, right")]:
        xx = np.linspace(-span,0,400) if sign==-1 else np.linspace(0,span,400)
        f.add_trace(go.Scatter(x=xx,y=-sign*kappa*exact_wavefunction(xx,alpha,mass),
                              name=label,line=dict(color="#5356b5",dash="dash")),row=2,col=1)
    f.add_vrect(x0=-epsilon,x1=epsilon,fillcolor="#da9b36",opacity=.11,line_width=0,row="all",col=1)
    f.update_xaxes(range=[-span,span],title_text="Position x",row=2,col=1)
    st.plotly_chart(layout(f,650),width='stretch')
    c=st.columns(3)
    c[0].metric("Finite-well jump across ±ε",f"{jump:.4f}")
    c[1].metric("Delta jump using numerical ψε(0)",f"{limit_jump:.4f}")
    c[2].metric("Exact delta jump",f"{-2*kappa**1.5:.4f}")
    st.latex(r"-\frac{\hbar^2}{2m}\psi''+V\psi=E\psi")
    st.markdown("Integrate the equation over a shrinking interval containing zero. The finite energy contribution tends to zero while the potential term survives.")
    st.latex(r"\psi'(0^+)-\psi'(0^-)=-\frac{2m\alpha}{\hbar^2}\psi(0)")
    st.write("The finite-well slope is continuous; the quantity above compares slopes at two different boundary points. In the singular limit they become the one-sided derivatives at the same point.")
    with st.expander("Where does the curvature go?"):
        dd = 2*mass*(state.potential-state.energy)*state.psi
        f = go.Figure(go.Scatter(x=xp,y=dd[visible],line=dict(color="#b36b00"),name="Finite-well ψ″"))
        f.update_xaxes(title="Position x");f.update_yaxes(title="Curvature ψ″")
        st.plotly_chart(layout(f,300),width='stretch')
        st.write("Inside the narrow attractive well the curvature concentrates. Its integral gives the change in slope. The exact delta-state second derivative is a distribution, not an ordinary curve at zero.")

with third:
    st.subheader("Find the only allowed negative eigenenergy.")
    trial_ratio=st.slider("Trial energy magnitude / exact magnitude",0.05,3.,0.5,0.05)
    trial_e=trial_ratio*exact
    trial_k=np.sqrt(-2*mass*trial_e)
    residual=trial_jump(trial_e,mass)+2*mass*alpha
    f=go.Figure()
    f.add_trace(go.Scatter(x=xp,y=np.exp(-trial_k*np.abs(xp)),name="Trial ψ(0)=1",line=dict(color="#007f83",width=3)))
    f.add_trace(go.Scatter(x=xp,y=np.exp(-kappa*np.abs(xp)),name="Allowed shape",line=dict(color="#5356b5",dash="dash")))
    f.update_xaxes(title="Position x");f.update_yaxes(title="Rescaled ψ")
    st.plotly_chart(layout(f,340),width='stretch')
    a1,a2,a3=st.columns(3)
    a1.metric("Trial energy",f"{trial_e:.5f}")
    a2.metric("Trial slope jump",f"{trial_jump(trial_e,mass):.5f}")
    a3.metric("Boundary residual",f"{residual:+.5f}")
    if abs(residual)<1e-9:
        st.success("The boundary condition is satisfied. This is the unique bound-state energy.")
    else:
        st.info("Adjust the trial energy until its actual slope jump equals −2mα and the residual vanishes.")
    st.latex(r"-2\kappa=-2m\alpha/\hbar^2\implies E=-m\alpha^2/(2\hbar^2)")
    st.subheader("Convergence as ε → 0")
    es=np.geomspace(max(0.025,epsilon/16),max(epsilon,0.25),8)
    vals=[cached_well(alpha,float(e),mass,resolution).energy for e in es]
    f=go.Figure(go.Scatter(x=es,y=vals,name="Numerical Eε",mode="lines+markers",line=dict(color="#007f83",width=3)))
    f.add_hline(y=exact,line_dash="dash",line_color="#5356b5",annotation_text="Exact delta energy")
    f.update_xaxes(type="log",title="Well half-width ε (log scale)")
    f.update_yaxes(title="Ground-state energy")
    st.plotly_chart(layout(f,360),width='stretch')
    st.caption("Finite domain and mesh cause numerical error. Changing mesh resolution checks discretization; shrinking the well checks a different, physical limit.")
