import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import scipy.linalg as la
import pandas as pd
import sympy as sp

# --------------------------------------------------------
# NUMERICAL METHODS & MATRIX DECOMPOSITIONS
# --------------------------------------------------------
def custom_cholesky(A):
    """Computes the Cholesky Decomposition A = GG^T"""
    n = A.shape[0]
    G = np.zeros_like(A, dtype=float)
    for k in range(n):
        sum_sq = sum(G[k, p]**2 for p in range(k))
        val = A[k, k] - sum_sq
        if val <= 1e-10: # Added tolerance for numerical stability
            raise ValueError("Matrix is not positive definite!")
        G[k, k] = np.sqrt(val)
        for i in range(k+1, n):
            sum_prod = sum(G[i, p] * G[k, p] for p in range(k))
            G[i, k] = (A[i, k] - sum_prod) / G[k, k]
    return G

def classical_gram_schmidt(A):
    """Computes the QR decomposition using Classical Gram-Schmidt"""
    m, n = A.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))
    for k in range(n):
        z = A[:, k].astype(float)
        for i in range(k):
            R[i, k] = np.dot(Q[:, i], A[:, k])
            z = z - R[i, k] * Q[:, i]
        R[k, k] = la.norm(z)
        if R[k, k] > 1e-10:
            Q[:, k] = z / R[k, k]
    return Q, R

def solve_ls_normal_equations(A, b):
    """Solve Least Squares using Normal Equations & Cholesky"""
    C = A.T @ A
    d = A.T @ b
    # Use scipy's robust solver for the SPD system
    x = la.solve(C, d, assume_a='pos')
    return x

def solve_ls_svd(A, b):
    """Solve Least Squares using SVD (via robust lstsq solver)"""
    x, _, _, _ = la.lstsq(A, b)
    return x

def solve_ls_qr(A, b):
    """Solve Least Squares using QR Decomposition"""
    Q, R = la.qr(A, mode='economic')
    rhs = Q.T @ b
    x = la.solve_triangular(R, rhs)
    return x

def newton_1d_iterator(f_str, df_str, x0, tol=1e-8, max_iter=20):
    """Performs Newton's method for a 1D function from string."""
    x_sym = sp.symbols('x')
    try:
        f = sp.lambdify(x_sym, sp.sympify(f_str), 'numpy')
        df = sp.lambdify(x_sym, sp.sympify(df_str), 'numpy')
    except (sp.SympifyError, SyntaxError):
        raise ValueError("Invalid function or derivative expression.")

    x = float(x0)
    history = {'Iteration': [], 'x_n': [], 'f(x_n)': [], 'df(x_n)': [], 'x_n+1': []}
    
    for i in range(max_iter):
        fx = f(x)
        dfx = df(x)
        
        if abs(dfx) < 1e-12:
            st.warning("Derivative is near zero. Newton's method fails.")
            break
        
        x_new = x - fx / dfx
        history['Iteration'].append(i)
        history['x_n'].append(x)
        history['f(x_n)'].append(fx)
        history['df(x_n)'].append(dfx)
        history['x_n+1'].append(x_new)
        
        if abs(x_new - x) < tol:
            break
        x = x_new
    return pd.DataFrame(history)

# --------------------------------------------------------
# UTILITY & VISUALIZATION FUNCTIONS
# --------------------------------------------------------
def parse_matrix(matrix_str):
    """Parses a comma or space-separated string into a NumPy array."""
    try:
        lines = matrix_str.strip().split('\n')
        matrix = [list(map(float, line.replace(',', ' ').split())) for line in lines if line.strip()]
        return np.array(matrix)
    except Exception:
        return None

def matrix_to_latex(A, precision=4):
    """Generates LaTeX code for displaying a dynamic NumPy array."""
    if A is None: return ""
    if A.ndim == 1: A = A.reshape(-1, 1)
    if A.shape[0] > 10 or A.shape[1] > 10: return r"\text{Matrix too large to display}"
    
    latex_str = r"\begin{pmatrix} "
    for i in range(A.shape[0]):
        latex_str += " & ".join([f"{val:.{precision}g}" for val in A[i]])
        if i < A.shape[0] - 1: latex_str += r" \\ "
    latex_str += r" \end{pmatrix}"
    return latex_str

def plot_eigen_transform(A, eig_vecs):
    """Visualizes the transformation of eigenvectors vs regular vectors."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    v1 = eig_vecs[:, 0].real
    u = np.array([v1[1], -v1[0]]) # A vector orthogonal to v1

    # Before
    ax1.quiver(0, 0, v1[0], v1[1], angles='xy', scale_units='xy', scale=1, color='r', label=r'Eigenvector $\mathbf{v}_1$')
    ax1.quiver(0, 0, u[0], u[1], angles='xy', scale_units='xy', scale=1, color='b', label=r'Regular Vector $\mathbf{u}$')
    ax1.set_xlim(-2, 2); ax1.set_ylim(-2, 2)
    ax1.set_title('Original Space'); ax1.legend(); ax1.set_aspect('equal'); ax1.grid(True)

    # After
    Av1 = A @ v1
    Au = A @ u
    max_lim = np.max(np.abs(np.hstack([Av1, Au]))) + 1
    ax2.quiver(0, 0, Av1[0], Av1[1], angles='xy', scale_units='xy', scale=1, color='r', label=r'$\mathbf{A}\mathbf{v}_1$ (Scaled)')
    ax2.quiver(0, 0, v1[0], v1[1], angles='xy', scale_units='xy', scale=1, color='r', alpha=0.3, ls='--')
    ax2.quiver(0, 0, Au[0], Au[1], angles='xy', scale_units='xy', scale=1, color='b', label=r'$\mathbf{A}\mathbf{u}$ (Rotated)')
    ax2.set_xlim(-max_lim, max_lim); ax2.set_ylim(-max_lim, max_lim)
    ax2.set_title('Transformed Space'); ax2.legend(); ax2.set_aspect('equal'); ax2.grid(True)
    
    plt.tight_layout()
    return fig

# --------------------------------------------------------
# STREAMLIT APP LAYOUT
# --------------------------------------------------------
st.set_page_config(page_title="Numerical Methods Explorer", layout="wide")
st.title("Interactive Numerical Methods Explorer")
st.markdown("*By Dr Nouralden Mohammed*")

tab1, tab2, tab3, tab4 = st.tabs(["Matrix Decompositions", "Least Squares & Conditioning", "Curve Fitting Models", "Nonlinear Solvers"])

# --- TAB 1: MATRIX DECOMPOSITIONS ---
with tab1:
    st.header("Matrix Decompositions")
    decomp_type = st.radio("Select Decomposition:", ["Eigen-Decomposition", "Cholesky", "Gram-Schmidt (QR)", "SVD"], horizontal=True)
    
    col1, col2 = st.columns([1, 2])
    with col1:
        if decomp_type == "Eigen-Decomposition":
            st.markdown("**Input Square Matrix A:**")
            mat_str = st.text_area("Matrix A", "4, 1\n2, 3", key="eig_A", height=100)
        elif decomp_type == "Cholesky":
            st.markdown("**Input Symmetric Positive Definite Matrix A:**")
            mat_str = st.text_area("Matrix A", "4, 12, -16\n12, 37, -43\n-16, -43, 98", key="chol_A", height=150)
        elif decomp_type == "Gram-Schmidt (QR)":
            st.markdown("**Input Matrix A (columns are basis vectors):**")
            mat_str = st.text_area("Matrix A", "1, 2, 1\n1, 1, 2\n2, 1, 1", key="qr_A", height=150)
        elif decomp_type == "SVD":
            st.markdown("**Input Matrix A (m x n):**")
            mat_str = st.text_area("Matrix A", "1, 1\n1, 1\n0, 0", key="svd_A", height=150)

    A = parse_matrix(mat_str)

    with col2:
        if A is None:
            st.warning("Please enter a valid numeric matrix.")
        else:
            st.latex(r"\mathbf{A} = " + matrix_to_latex(A))
            st.markdown("---")
            
            if decomp_type == "Eigen-Decomposition":
                if A.shape[0] != A.shape[1]:
                    st.error("Eigen-decomposition requires a square matrix.")
                else:
                    try:
                        eig_vals, eig_vecs = la.eig(A)
                        st.markdown("**Eigenvalues $\\lambda$:**")
                        st.code(np.round(eig_vals, 4))
                        st.markdown("**Eigenvectors $\\mathbf{v}$ (as columns):**")
                        st.latex(r"\mathbf{V} = " + matrix_to_latex(eig_vecs))
                        if A.shape == (2,2):
                            st.pyplot(plot_eigen_transform(A, eig_vecs))
                    except Exception as e:
                        st.error(f"Could not compute eigenvalues: {e}")

            elif decomp_type == "Cholesky":
                if A.shape[0] != A.shape[1]:
                    st.error("Cholesky requires a square matrix.")
                else:
                    try:
                        G = custom_cholesky(A)
                        st.success("Matrix is Positive Definite!")
                        st.markdown("**Resulting Lower Triangular Matrix G:**")
                        st.latex(r"\mathbf{G} = " + matrix_to_latex(G))
                        st.markdown("**Verification ($G G^T = A$):**")
                        st.latex(r"\mathbf{G}\mathbf{G}^T = " + matrix_to_latex(G @ G.T))
                    except ValueError as e:
                        st.error(f"Error: {e}")

            elif decomp_type == "Gram-Schmidt (QR)":
                Q, R = classical_gram_schmidt(A)
                st.markdown("**Orthonormal Matrix Q:**")
                st.latex(r"\mathbf{Q} = " + matrix_to_latex(Q))
                st.markdown("**Upper Triangular Matrix R:**")
                st.latex(r"\mathbf{R} = " + matrix_to_latex(R))
                st.markdown("**Verification ($Q R = A$):**")
                st.latex(r"\mathbf{Q}\mathbf{R} = " + matrix_to_latex(Q @ R))

            elif decomp_type == "SVD":
                U, S_vals, VT = la.svd(A)
                Sigma = np.zeros(A.shape)
                Sigma[:min(A.shape), :min(A.shape)] = np.diag(S_vals)
                st.markdown("**Left Singular Vectors U:**"); st.latex(r"\mathbf{U} = " + matrix_to_latex(U))
                st.markdown("**Singular Values $\\sigma_i$:**"); st.code(np.round(S_vals, 4))
                st.markdown("**Right Singular Vectors V^T:**"); st.latex(r"\mathbf{V}^T = " + matrix_to_latex(VT))
                st.markdown("**Verification ($U \\Sigma V^T = A$):**"); st.latex(r"\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^T = " + matrix_to_latex(U @ Sigma @ VT))

# --- TAB 2: LEAST SQUARES & CONDITIONING ---
with tab2:
    st.header("Least Squares and Matrix Conditioning")
    
    st.subheader("1. Comparing Least Squares Solution Methods")
    st.markdown("Solve the overdetermined system $\mathbf{A}\mathbf{x} = \mathbf{b}$ using three different numerical algorithms.")
    
    col3, col4 = st.columns([1, 2])
    with col3:
        mat_str_ls = st.text_area("Design Matrix A (m x n)", "1, 2\n1, 4\n1, 6", key="ls_A", height=150)
        b_str_ls = st.text_area("Observation Vector b (m x 1)", "1\n1\n1", key="ls_b", height=100)
        A_ls, b_ls = parse_matrix(mat_str_ls), parse_matrix(b_str_ls)
        
    with col4:
        if A_ls is not None and b_ls is not None:
            b_ls = b_ls.flatten()
            if A_ls.shape[0] != len(b_ls):
                st.error("Matrix A row count must match Vector b length.")
            else:
                st.markdown("**Method 1: Normal Equations**")
                try:
                    x_ne = solve_ls_normal_equations(A_ls, b_ls)
                    st.latex(r"\mathbf{x}_{LS} = " + matrix_to_latex(x_ne))
                except Exception as e:
                    st.error(f"Normal Equations failed: {e}")
                st.markdown("**Method 2: SVD (via `lstsq`)**"); st.latex(r"\mathbf{x}_{LS} = " + matrix_to_latex(solve_ls_svd(A_ls, b_ls)))
                st.markdown("**Method 3: QR Decomposition**"); st.latex(r"\mathbf{x}_{LS} = " + matrix_to_latex(solve_ls_qr(A_ls, b_ls)))

    st.markdown("---")
    st.subheader("2. Exploring Matrix Conditioning")
    st.markdown(r"""
    An **ill-conditioned** matrix is highly sensitive to small changes in input. The Normal Equations method is particularly unstable because it squares the condition number: $\kappa(\mathbf{A}^T\mathbf{A}) = [\kappa(\mathbf{A})]^2$.
    """)
    
    col5, col6 = st.columns([1, 2])
    with col5:
        mat_str_cond = st.text_area("Matrix A", "1, 1\n1, 1.001", key="cond_A", height=100)
        b_str_cond = st.text_area("Vector b", "2\n2.001", key="cond_b", height=100)
        A_cond, b_cond = parse_matrix(mat_str_cond), parse_matrix(b_str_cond)

    with col6:
        if A_cond is not None and b_cond is not None:
            b_cond = b_cond.flatten()
            kappa_A = np.linalg.cond(A_cond)
            kappa_ATA = np.linalg.cond(A_cond.T @ A_cond)
            st.metric("Condition Number of A, $\\kappa(A)$", f"{kappa_A:,.2f}")
            st.metric("Condition Number of $A^T A$, $\\kappa(A^T A)$", f"{kappa_ATA:,.2f}")
            st.info(f"Note that $\\kappa(A^T A) \\approx [\\kappa(A)]^2$, which is why this method can be unstable.")
            
            st.markdown("**Solving $\mathbf{Ax=b}$**")
            x_sol = la.solve(A_cond, b_cond)
            st.latex(r"\mathbf{x} = " + matrix_to_latex(x_sol))
            st.markdown("Try making a tiny change to vector **b** (e.g., from 2.001 to 2.002) and observe the massive change in the solution **x**.")

# --- TAB 3: CURVE FITTING ---
with tab3:
    st.header("Least Squares Curve Fitting")
    st.markdown("Fit a model to noisy data by minimizing the sum of squared residuals.")
    
    col7, col8 = st.columns([1, 2.5])
    with col7:
        st.markdown("**True Function (Hidden from Solver):**")
        st.latex("y = a_0 + a_1 x + a_2 x^2")
        true_a0 = st.slider("True a0", -5.0, 5.0, 3.0, key="cf_a0")
        true_a1 = st.slider("True a1", -5.0, 5.0, -2.0, key="cf_a1")
        true_a2 = st.slider("True a2", -2.0, 2.0, 0.5, key="cf_a2")
        
        noise_std = st.slider("Noise Level (Std Dev)", 0.0, 10.0, 2.5, key="cf_noise")
        n_points = st.slider("Number of Data Points", 5, 100, 30, key="cf_n")
        
        fit_model = st.selectbox("Select Model to Fit:", ["Linear (deg 1)", "Quadratic (deg 2)", "Cubic (deg 3)"])
        
    with col8:
        np.random.seed(42)
        x_data = np.linspace(0.1, 10, n_points)
        y_true = true_a0 + true_a1 * x_data + true_a2 * (x_data**2)
        y_noisy = y_true + np.random.randn(n_points) * noise_std
        
        deg = 1 if "Linear" in fit_model else (2 if "Quadratic" in fit_model else 3)
        A_fit = np.vstack([x_data**i for i in range(deg + 1)]).T
        coeffs = solve_ls_normal_equations(A_fit, y_noisy)
        y_fit = A_fit @ coeffs
        
        coeff_str = ", ".join([f"a_{i} = {c:.4f}" for i, c in enumerate(coeffs)])
        st.markdown(f"**Fitted Parameters:** ${coeff_str}$")
            
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(x_data, y_true, 'g--', lw=2, label="True Underlying Function")
        ax.scatter(x_data, y_noisy, color='red', alpha=0.7, label="Noisy Data")
        ax.plot(x_data, y_fit, 'b-', lw=2, label=f"Least Squares Fit ({fit_model})")
        
        for i in range(n_points):
            ax.plot([x_data[i], x_data[i]], [y_noisy[i], y_fit[i]], color='gray', ls=':', alpha=0.5)
            
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_title("Least Squares Curve Fitting")
        ax.legend(); ax.grid(True, ls=":", alpha=0.6); ax.set_ylim(np.min(y_noisy)-5, np.max(y_noisy)+5)
        st.pyplot(fig, clear_figure=True)
        
        ss_res = np.sum((y_noisy - y_fit)**2)
        ss_tot = np.sum((y_noisy - np.mean(y_noisy))**2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 1
        st.metric(label="Goodness of Fit ($R^2$)", value=f"{r2:.4f}")

# --- TAB 4: NONLINEAR SOLVERS ---
with tab4:
    st.header("Nonlinear Equation Solvers")
    
    st.subheader("1. Newton's Method (1D)")
    st.markdown(r"Iteratively finds a root of $f(x)=0$ using the formula: $x_{n+1} = x_n - \frac{f(x_n)}{f'(x_n)}$")
    
    col9, col10 = st.columns(2)
    with col9:
        f_str = st.text_input("Enter function f(x)", "log(x) - exp(-x)")
        df_str = st.text_input("Enter derivative f'(x)", "1/x + exp(-x)")
        x0_1d = st.number_input("Initial Guess x_0", value=1.0)
    
    with col10:
        try:
            history_df = newton_1d_iterator(f_str, df_str, x0_1d)
            st.dataframe(history_df.style.format("{:.6f}"))
            st.success(f"Converged to root: **{history_df['x_n+1'].iloc[-1]:.8f}**")
        except Exception as e:
            st.error(f"Error: {e}. Please check your function expressions and initial guess.")

    st.markdown("---")
    st.subheader("2. Newton's Method for Systems")
    st.markdown(r"Solves $\mathbf{F}(\mathbf{x})=\mathbf{0}$ by iteratively solving the linear system $\mathbf{J}(\mathbf{x}_n) \Delta\mathbf{x} = -\mathbf{F}(\mathbf{x}_n)$ for the update step $\Delta\mathbf{x}$.")
    
    col11, col12 = st.columns(2)
    with col11:
        st.markdown("**Define System F(x, y) = 0:**")
        f_sys_str = st.text_input("Enter f(x, y)", "x**3 - 3*x*y**2 - 1", key="sys_f")
        g_sys_str = st.text_input("Enter g(x, y)", "3*x**2*y - y**3", key="sys_g")
        
        x0_sys_x = st.number_input("Initial Guess x_0", value=-0.6, key="sys_x0")
        x0_sys_y = st.number_input("Initial Guess y_0", value=0.6, key="sys_y0")
        
        def newton_system_iterator(F, J, x0, tol=1e-8, max_iter=20):
            X = np.array(x0, dtype=float)
            history = [X]
            for i in range(max_iter):
                try:
                    delta_X = la.solve(J(X), -F(X))
                except la.LinAlgError:
                    st.warning(f"Singular Jacobian matrix encountered at iteration {i}. Newton's method fails.")
                    break
                X_new = X + delta_X
                history.append(X_new)
                if la.norm(delta_X) < tol: break
                X = X_new
            return history

    with col12:
        try:
            x_sym, y_sym = sp.symbols('x y')
            f_expr = sp.sympify(f_sys_str)
            g_expr = sp.sympify(g_sys_str)
            
            st.markdown("**Parsed System:**")
            st.latex(rf"\begin{{cases}} f(x, y) = {sp.latex(f_expr)} = 0 \\ g(x, y) = {sp.latex(g_expr)} = 0 \end{{cases}}")
            
            J_matrix = sp.Matrix([[sp.diff(f_expr, x_sym), sp.diff(f_expr, y_sym)],
                                  [sp.diff(g_expr, x_sym), sp.diff(g_expr, y_sym)]])
            st.markdown("**Analytical Jacobian $\mathbf{J}(x, y)$:**")
            st.latex(sp.latex(J_matrix))
            
            f_lam = sp.lambdify((x_sym, y_sym), f_expr, 'numpy')
            g_lam = sp.lambdify((x_sym, y_sym), g_expr, 'numpy')
            df_dx = sp.lambdify((x_sym, y_sym), J_matrix[0, 0], 'numpy')
            df_dy = sp.lambdify((x_sym, y_sym), J_matrix[0, 1], 'numpy')
            dg_dx = sp.lambdify((x_sym, y_sym), J_matrix[1, 0], 'numpy')
            dg_dy = sp.lambdify((x_sym, y_sym), J_matrix[1, 1], 'numpy')

            def F_sys(X):
                val_f = np.array(f_lam(X[0], X[1]), dtype=float).item()
                val_g = np.array(g_lam(X[0], X[1]), dtype=float).item()
                return np.array([val_f, val_g])

            def J_sys(X):
                v00 = np.array(df_dx(X[0], X[1]), dtype=float).item()
                v01 = np.array(df_dy(X[0], X[1]), dtype=float).item()
                v10 = np.array(dg_dx(X[0], X[1]), dtype=float).item()
                v11 = np.array(dg_dy(X[0], X[1]), dtype=float).item()
                return np.array([[v00, v01], [v10, v11]])

            history_sys = newton_system_iterator(F_sys, J_sys, [x0_sys_x, x0_sys_y])
            history_sys_df = pd.DataFrame(history_sys, columns=['x_n', 'y_n'])
            history_sys_df.index.name = "Iteration"
            st.dataframe(history_sys_df.style.format("{:.6f}"))
            
            if len(history_sys) > 1:
                final_root = history_sys_df.iloc[-1]
                st.success(f"Converged to root: **({final_root['x_n']:.8f}, {final_root['y_n']:.8f})**")
        except Exception as e:
            st.error(f"Error evaluating system: {e}. Please check your mathematical expressions.")