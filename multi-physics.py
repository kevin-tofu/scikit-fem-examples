import numpy as np

import skfem
from skfem.helpers import dot, ddot, grad, sym_grad, eye, trace, div
from skfem.models.elasticity import lame_parameters
from skfem.models.elasticity import linear_elasticity

import utils
import visualize


x_len, y_len, z_len = 3.0, 3.0, 10.0  # The size of Box
mesh_size = 0.3
displacement_scale = 1

# mesh = skfem.MeshHex().refined(3).with_defaults()
mesh = utils.create_box_hex(x_len, y_len, z_len, mesh_size)
element = skfem.ElementHex1()
T_basis = skfem.Basis(mesh, element)

# Parameters
k = 0.04 # W/(mm·K)
h = 2e-6 #W/(mm²·K)
T_env = 300.0
T_src = T_env + 300.0


@skfem.BilinearForm
def heat_form(u, v, w):
    return w.k * dot(grad(u), grad(v))


@skfem.LinearForm
def heat_load(v, w):
    # w.Q = 0
    # without Internal heat generation
    return w.Q * v
    # return 0.0 * v


@skfem.BilinearForm
def robin_form(u, v, w):
    # Surface integral (heat radiation term)
    return h * u * v


@skfem.LinearForm
def robin_load(v, w):
    # Temperature difference from outside temperature
    return h * T_env * v


# T_dofs_top = T_basis.with_elements(lambda x: x[2] == z_len)
T_facets_top = mesh.facets_satisfying(lambda x: abs(x[2] - z_len) < 1e-9)
T_facet_basis_top = skfem.FacetBasis(mesh, element, facets=T_facets_top)
T_dofs_bottom = T_basis.get_dofs(lambda x: x[2] == 0.0)
T_A = skfem.asm(heat_form, T_basis, k=k)
T_b = skfem.asm(heat_load, T_basis, Q=0.0)
T_A += skfem.asm(robin_form, T_facet_basis_top, h=h)
T_b += skfem.asm(robin_load, T_facet_basis_top, h=h, T_env=T_env)

T_sol = skfem.solve(
    *skfem.condense(
        T_A, T_b, D=T_dofs_bottom, x=np.full(T_dofs_bottom.N, T_src)
    )
)

print("Computed temperature range:", T_sol.min(), "→", T_sol.max())


#
# --- 2. Structural problem ---
#
E = 210e3
nu = 0.3
lam, mu = lame_parameters(E, nu)
T_std = 300.0
F_facet_ids = mesh.facets_satisfying(
    lambda x: np.isclose(x[2], z_len)
)
fbasis = skfem.FacetBasis(mesh, element, facets=F_facet_ids)
total_force = 100.0  # [N]


@skfem.Functional
def surface_measure(w):
    return 1.0


pressure = total_force / surface_measure.assemble(fbasis)


s_element = skfem.ElementVector(element)
s_basis = skfem.Basis(mesh, s_element)


@skfem.LinearForm
def l_comp(v, w):
    return pressure * dot(w.n, v)


@skfem.LinearForm
def thermal_load(v, w):
    ΔT = w.ΔT
    # return -3 * w.lam * w.alpha * ΔT * div(v)
    return -(3*w.lam + 2*w.mu) * w.alpha * ΔT * div(v)


ΔT_field = T_basis.interpolate(T_sol - T_std)
w = dict(alpha=1e-5, ΔT=ΔT_field, lam=lam, mu=mu)

s_A = linear_elasticity(lam, mu).assemble(s_basis)
s_b = skfem.asm(thermal_load, s_basis, **w)
s_b += l_comp.assemble(fbasis)
u_both = skfem.solve(*skfem.condense(s_A, s_b, D=s_basis.get_dofs()))


visualize.export_mesh_with_info(
    mesh,
    point_data_names=["heat", "u"],
    point_data_values=[T_sol, u.reshape(-1, 3)],
    filepath="ThermoElastic.vtu"
)
