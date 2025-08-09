# app.py
import streamlit as st
import numpy as np
import plotly.graph_objects as go

# --- settings
r = 2.0
epsilon = 0.06            # thickness tolerance for slice
grid_size = 28            # main 3D grid resolution (change for speed)
wv_grid = 200             # resolution for 2D WV/UV/UW screens

# default function string
DEFAULT_F = "x**2 + y**2 + z**2 + w**2 + v**2 + u**2 - r**2"

# evaluate function safely-ish
def compiled_eval(func_str, x, y, z, w, v, u):
    allowed = {"np": np, "x": x, "y": y, "z": z, "w": w, "v": v, "u": u, "r": r}
    return eval(func_str, {"__builtins__": {}}, allowed)

# create main 3D slice surface points where f ~ 0
def compute_3d_slice(func_str, w_val, v_val):
    xs = np.linspace(-r, r, grid_size)
    ys = np.linspace(-r, r, grid_size)
    zs = np.linspace(-r, r, grid_size)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing='ij')
    F = compiled_eval(func_str, X, Y, Z, w_val, v_val, 0.0)
    mask = np.abs(F) < epsilon
    return X[mask].ravel(), Y[mask].ravel(), Z[mask].ravel()

# compute 2D field for w-v plane: fix x,y,z=0
def compute_wv_field(func_str):
    wv = np.linspace(-r, r, wv_grid)
    W, V = np.meshgrid(wv, wv, indexing='xy')
    F = compiled_eval(func_str, 0.0, 0.0, 0.0, W, V, 0.0)
    return W, V, F

# compute uv and uw similarly (we reuse compiled_eval)
def compute_uv_field(func_str, w_fixed=0.0):
    uv = np.linspace(-r, r, wv_grid)
    U, V = np.meshgrid(uv, uv, indexing='xy')
    F = compiled_eval(func_str, 0.0, 0.0, 0.0, w_fixed, V, U)
    return U, V, F

def compute_uw_field(func_str, v_fixed=0.0):
    uw = np.linspace(-r, r, wv_grid)
    U, W = np.meshgrid(uw, uw, indexing='xy')
    F = compiled_eval(func_str, 0.0, 0.0, 0.0, W, v_fixed, U)
    return U, W, F

# 3D scatter of v-w-u points where f ~ 0 (coarse)
def compute_vwu_points(func_str):
    pts = np.linspace(-r, r, 25)
    V, W, U = np.meshgrid(pts, pts, pts, indexing='xy')
    F = compiled_eval(func_str, 0.0, 0.0, 0.0, W, V, U)
    mask = np.abs(F) < epsilon
    return V[mask].ravel(), W[mask].ravel(), U[mask].ravel()

# --- Streamlit UI ---
st.set_page_config(layout="wide", page_title="4D/5D/6D Slicer")
st.title("Multi-Dimensional Slicer — Streamlit + Plotly")

# sidebar menu: screens
screen = st.sidebar.radio("Choose screen", ["Main 3D slice", "W–V view", "U–V view", "U–W view", "V–W–U 3D view"])

# function input (present on every screen)
func_input = st.sidebar.text_area("Function f(x,y,z,w,v,u) = 0", value=DEFAULT_F, height=80)
st.sidebar.caption("Use variables x,y,z,w,v,u and np for numpy (e.g. np.sin).")

# dimension controls (shared)
st.sidebar.markdown("### Slice controls")
w_val = st.sidebar.number_input("w (4D)", value=0.0, step=0.05, format="%.3f")
v_val = st.sidebar.number_input("v (5D)", value=0.0, step=0.05, format="%.3f")
u_val = st.sidebar.number_input("u (6D)", value=0.0, step=0.05, format="%.3f")

# quick step buttons (simulate keyboard up/down)
col1, col2, col3 = st.sidebar.columns(3)
if col1.button("w +"): w_val += 0.05
if col2.button("w -"): w_val -= 0.05
if col3.button("reset w"): w_val = 0.0
col4, col5, col6 = st.sidebar.columns(3)
if col4.button("v +"): v_val += 0.05
if col5.button("v -"): v_val -= 0.05
if col6.button("reset v"): v_val = 0.0
col7, col8, col9 = st.sidebar.columns(3)
if col7.button("u +"): u_val += 0.05
if col8.button("u -"): u_val -= 0.05
if col9.button("reset u"): u_val = 0.0

# show current coords
st.sidebar.markdown(f"**Current:** w={w_val:.3f}, v={v_val:.3f}, u={u_val:.3f}")

# main content
try:
    if screen == "Main 3D slice":
        st.header("Main 3D slice (plot points where f ~ 0)")
        Xs, Ys, Zs = compute_3d_slice(func_input, w_val, v_val)
        if Xs.size == 0:
            st.warning("No points found in slice (try increasing epsilon or changing w/v).")
        fig = go.Figure(data=go.Scatter3d(x=Xs, y=Ys, z=Zs, mode='markers', marker=dict(size=3)))
        fig.update_layout(scene=dict(xaxis_title='x', yaxis_title='y', zaxis_title='z'))
        st.plotly_chart(fig, use_container_width=True, height=700)

    elif screen == "W–V view":
        st.header("W–V view (contour / heatmap of f(0,0,0,w,v))")
        W, V, F = compute_wv_field(func_input)
        im = 255*(1 - np.clip(np.abs(F)/np.max(np.abs(F)), 0, 1))
        st.image(im.astype(np.uint8), use_container_width=True)
        st.write(f"Current (w,v) = ({w_val:.3f}, {v_val:.3f})")
        scatter = go.Figure()
        scatter.add_trace(go.Scatter(x=W[0,:], y=V[:,0], mode='markers', marker=dict(size=1, opacity=0)))
        scatter.add_trace(go.Scatter(x=[w_val], y=[v_val], mode='markers', marker=dict(size=8, color='red')))
        scatter.update_layout(yaxis=dict(scaleanchor="x", scaleratio=1), xaxis_title='w', yaxis_title='v')
        st.plotly_chart(scatter, use_container_width=True, height=400)

    elif screen == "U–V view":
        st.header("U–V view (f(0,0,0,w=const, v, u))")
        U, V, F = compute_uv_field(func_input, w_fixed=w_val)
        im = 255*(1 - np.clip(np.abs(F)/np.max(np.abs(F)), 0, 1))
        st.image(im.astype(np.uint8), use_container_width=True)
        st.write(f"Fixing w={w_val:.3f}. Current (u,v)=({u_val:.3f},{v_val:.3f})")
        scatter = go.Figure()
        scatter.add_trace(go.Scatter(x=[u_val], y=[v_val], mode='markers', marker=dict(size=8, color='red')))
        scatter.update_layout(xaxis_title='u', yaxis_title='v')
        st.plotly_chart(scatter, use_container_width=True, height=350)

    elif screen == "U–W view":
        st.header("U–W view (f(0,0,0,w,v=const,u))")
        U, W, F = compute_uw_field(func_input, v_fixed=v_val)
        im = 255*(1 - np.clip(np.abs(F)/np.max(np.abs(F)), 0, 1))
        st.image(im.astype(np.uint8), use_container_width=True)
        st.write(f"Fixing v={v_val:.3f}. Current (u,w)=({u_val:.3f},{w_val:.3f})")
        scatter = go.Figure()
        scatter.add_trace(go.Scatter(x=[u_val], y=[w_val], mode='markers', marker=dict(size=8, color='red')))
        scatter.update_layout(xaxis_title='u', yaxis_title='w')
        st.plotly_chart(scatter, use_container_width=True, height=350)

    else:  # V–W–U 3D view
        st.header("V–W–U 3D view (coarse set of points where f(0,0,0,w,v,u) ~ 0)")
        Vpts, Wpts, Upts = compute_vwu_points(func_input)
        if Vpts.size == 0:
            st.warning("No V-W-U points at this tolerance; try increasing epsilon or changing function.")
        fig = go.Figure(data=go.Scatter3d(x=Vpts, y=Wpts, z=Upts, mode='markers', marker=dict(size=3)))
        fig.update_layout(scene=dict(xaxis_title='v', yaxis_title='w', zaxis_title='u'))
        st.plotly_chart(fig, use_container_width=True, height=700)

except Exception as exc:
    st.error(f"Error evaluating function: {exc}")
    st.exception(exc)

st.markdown("---")
st.caption("Notes: keyboard captures in the browser are tricky — use the sidebar buttons or sliders for changing w,v,u. "
           "This app uses eval() with a restricted namespace; be careful with arbitrary input.")
