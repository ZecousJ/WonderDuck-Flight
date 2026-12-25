"""Linear solid FEA of the current STEP yoke in N, mm and MPa."""

import argparse
import json
from pathlib import Path

import gmsh
import numpy as np
import pyamg
from scipy.sparse.linalg import cg
from skfem import Basis, ElementTetP1, ElementVector, MeshTet, asm
from skfem.helpers import sym_grad
from skfem.models.elasticity import lame_parameters, linear_elasticity
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
YOUNG_MPA = 1898.7
POISSON = 0.35
STRENGTH_MPA = 42.8


def cad_mesh(cfg, size):
    """Mesh the STEP yoke and bonded bearing cap, preserving cavities and holes."""
    gmsh.initialize()
    gmsh.option.setNumber('General.Terminal', 0)
    try:
        gmsh.model.occ.importShapes(str(ROOT / 'cad/backpack.step'))
        gmsh.model.occ.synchronize()
        volumes = gmsh.model.getEntities(3)
        centres = np.array([gmsh.model.occ.getCenterOfMass(*v) for v in volumes])
        bearings = []
        axial_limits = []
        for label in ('inboard', 'outboard'):
            part = next(p for p in cfg['parts'] if p['name'] == f'bearing_{label}_L')
            index = np.argmin(np.linalg.norm(centres - np.array(part['com_m']) * 1000, axis=1))
            bounds = np.array(gmsh.model.getBoundingBox(*volumes[index]))
            bearings.append((bounds[:3] + bounds[3:]) / 2)
            axial_limits.append((bounds[1], bounds[4]))
        selected = []
        for name in ('04_yoke_L', '04c_bearing_cap_L'):
            part = next(p for p in cfg['parts'] if p['name'] == name)
            distances = np.linalg.norm(centres - np.array(part['com_m']) * 1000, axis=1)
            index = np.argmin(distances)
            if distances[index] > 0.01:
                raise ValueError(f'STEP and manifest disagree for {name}')
            selected.append(volumes[index])
        gmsh.model.occ.remove([v for v in volumes if v not in selected], recursive=True)
        gmsh.model.occ.fuse([selected[0]], [selected[1]])
        gmsh.model.occ.synchronize()
        if len(gmsh.model.getEntities(3)) != 1:
            raise ValueError('Yoke and bearing cap must form one bonded solid')

        x, _, z = np.array(cfg['axis_m']) * 1000
        groups = {name: [] for name in ('fixed', 'inboard', 'outboard', 'servo')}
        registers = []
        planes = []
        for dim, tag in gmsh.model.getEntities(2):
            bounds = np.array(gmsh.model.getBoundingBox(dim, tag))
            centre = np.array(gmsh.model.occ.getCenterOfMass(dim, tag))
            kind = gmsh.model.getType(dim, tag)
            in_foot_socket = (bounds[0] >= x - 16.001 and bounds[3] <= x + 16.001
                              and bounds[1] >= 65.399 and bounds[4] <= 82.601)
            if kind == 'Plane' and in_foot_socket and np.max(abs(bounds[[2, 5]] - 56.0)) < 0.001:
                groups['fixed'].append(tag)
            if kind == 'Cylinder' and abs(centre[0] - x) < 0.001 and abs(centre[2] - z) < 0.001:
                radius = (bounds[3] - bounds[0]) / 2
                if abs(radius - 4.60) < 0.001 and axial_limits[0][0] < centre[1] < axial_limits[0][1]:
                    groups['inboard'].append(tag)
                if abs(radius - 4.55) < 0.001 and axial_limits[1][0] < centre[1] < axial_limits[1][1]:
                    groups['outboard'].append(tag)
            if kind == 'Cylinder' and bounds[1] > axial_limits[1][1]:
                if abs(bounds[3] - bounds[0] - 8.) < .001 and abs(bounds[4] - bounds[1] - 3.) < .001:
                    registers.append(bounds[4])
            if kind == 'Plane' and abs(bounds[4] - bounds[1]) < .001:
                planes.append((centre[1], tag))
        if len(registers) != 2 or np.ptp(registers) > .001:
            raise ValueError(f'Expected two coplanar servo register shoulders: {registers}')
        groups['servo'] = [tag for y, tag in planes if abs(y - registers[0]) < .001]
        if any(not tags for tags in groups.values()):
            raise ValueError(f'Missing CAD load or support face: {groups}')

        gmsh.option.setNumber('Mesh.MeshSizeMax', size)
        gmsh.option.setNumber('Mesh.MeshSizeMin', min(0.5, size / 3))
        gmsh.option.setNumber('Mesh.MeshSizeFromCurvature', 12)
        gmsh.option.setNumber('Mesh.Algorithm3D', 1)
        gmsh.model.mesh.generate(3)
        node_tags, coordinates, _ = gmsh.model.mesh.getNodes()
        points = np.array(coordinates).reshape(-1, 3)
        lookup = np.full(int(max(node_tags)) + 1, -1, dtype=int)
        lookup[node_tags] = np.arange(len(node_tags))
        _, tetra_nodes = gmsh.model.mesh.getElementsByType(4)
        tetrahedra = lookup[np.array(tetra_nodes).reshape(-1, 4)]
        surfaces = {}
        for name, tags in groups.items():
            triangles = []
            for tag in tags:
                _, nodes = gmsh.model.mesh.getElementsByType(2, tag)
                triangles.append(lookup[np.array(nodes).reshape(-1, 3)])
            surfaces[name] = np.concatenate(triangles)
        exact_volume = sum(gmsh.model.occ.getMass(*v) for v in gmsh.model.getEntities(3))
        return MeshTet(points.T, tetrahedra.T), surfaces, exact_volume, np.array(bearings)
    finally:
        gmsh.finalize()


def surface_load(mesh, triangles, point, force, moment):
    """Area-weight nodal forces while preserving the requested resultant and moment."""
    xyz = mesh.p.T
    corners = xyz[triangles]
    areas = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0],
                                    corners[:, 2] - corners[:, 0]), axis=1) / 2
    weights = np.zeros(len(xyz))
    np.add.at(weights, triangles.ravel(), np.repeat(areas / 3, 3))
    nodes = np.flatnonzero(weights)
    rx, ry, rz = (xyz[nodes] - point).T
    matrices = np.zeros((len(nodes), 6, 3))
    matrices[:, :3] = np.eye(3)
    matrices[:, 3:, :] = np.array([
        [np.zeros(len(nodes)), -rz, ry],
        [rz, np.zeros(len(nodes)), -rx],
        [-ry, rx, np.zeros(len(nodes))],
    ]).transpose(2, 0, 1)
    gram = np.einsum('n,nij,nkj->ik', weights[nodes], matrices, matrices)
    coefficients = np.linalg.solve(gram, np.r_[force, moment])
    forces = weights[nodes, None] * np.einsum('nij,i->nj', matrices, coefficients)
    result = np.zeros((len(xyz), 3))
    result[nodes] = forces
    return result


def weighted_percentile(values, weights, quantile):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(np.interp(quantile * cumulative[-1], cumulative, values[order]))


def analyse(cfg, size, thrusts, displacement_file=None):
    mesh, surfaces, exact_volume, bearings = cad_mesh(cfg, size)
    basis = Basis(mesh, ElementVector(ElementTetP1()))
    lam, mu = lame_parameters(YOUNG_MPA, POISSON)
    stiffness = asm(linear_elasticity(lam, mu), basis).tocsr()
    fixed = basis.get_dofs(nodes=np.unique(surfaces['fixed'])).all()
    free = np.setdiff1d(np.arange(basis.N), fixed)
    matrix = stiffness[free][:, free]
    rigid = np.zeros((basis.N, 6))
    xyz = mesh.p.T - mesh.p.mean(axis=1)
    for axis in range(3):
        rigid[basis.nodal_dofs[axis], axis] = 1
        rotation = np.cross(np.eye(3)[axis], xyz)
        rigid[basis.nodal_dofs.T, 3 + axis] = rotation
    preconditioner = pyamg.smoothed_aggregation_solver(
        matrix, B=rigid[free], symmetry='symmetric').aspreconditioner()

    pivot = np.array(cfg['axis_m']) * 1000
    fractions = np.array([bearings[1, 1] - pivot[1], pivot[1] - bearings[0, 1]])
    fractions /= bearings[1, 1] - bearings[0, 1]
    force_vectors = []
    for axis in (0, 2):
        load = np.zeros((mesh.nvertices, 3))
        for label, centre, fraction in zip(('inboard', 'outboard'), bearings, fractions):
            load += surface_load(mesh, surfaces[label], centre,
                                 np.eye(3)[axis] * fraction, np.zeros(3))
        force_vectors.append(load)
    force_vectors.append(surface_load(mesh, surfaces['servo'], pivot,
                                      np.zeros(3), np.array([0., 1., 0.])))
    solutions = []
    for load in force_vectors:
        rhs = np.zeros(basis.N)
        rhs[basis.nodal_dofs.T] = load
        displacement = np.zeros(basis.N)
        displacement[free], info = cg(matrix, rhs[free], M=preconditioner,
                                      rtol=1e-9, atol=0., maxiter=3000)
        if info != 0:
            raise RuntimeError(f'Elasticity solver failed to converge: {info}')
        solutions.append(displacement)

    if displacement_file is not None:
        triangles = mesh.facets[:, mesh.boundary_facets()].T
        nodes, local = np.unique(triangles.ravel(), return_inverse=True)
        np.savez_compressed(displacement_file, xyz=mesh.p[:, nodes].T, faces=local.reshape(-1, 3),
                            unit_mm=np.stack([u[basis.nodal_dofs[:, nodes]].T for u in solutions]),
                            bearings=bearings, mesh_size_mm=size, pivot=pivot,
                            **{k: np.searchsorted(nodes, np.unique(surfaces[k]))
                               for k in ("inboard", "outboard", "servo")})

    strains = np.array([sym_grad(basis.interpolate(u)).mean(axis=-1) for u in solutions])
    volumes = basis.dx.sum(axis=1)
    cases = []
    for thrust in thrusts:
        worst = dict(max_displacement_mm=0., max_von_mises_MPa=0.,
                     volume_p99_von_mises_MPa=0., max_strain_energy_Nmm=0.,
                     max_layer_normal_tension_MPa=0., max_layer_shear_MPa=0.)
        for angle in range(-90, 91):
            radians = np.deg2rad(angle)
            for torque in (-780., 780.):
                factors = np.array([thrust * np.sin(radians), thrust * np.cos(radians), torque])
                displacement = factors @ np.array(solutions)
                strain = np.einsum('i,ijke->jke', factors, strains)
                trace = np.einsum('iie->e', strain)
                stress = 2 * mu * strain + lam * trace[None, None] * np.eye(3)[:, :, None]
                worst['max_layer_normal_tension_MPa'] = max(worst['max_layer_normal_tension_MPa'],
                                                            float(stress[2, 2].max()))
                worst['max_layer_shear_MPa'] = max(worst['max_layer_shear_MPa'],
                                                    float(np.hypot(stress[0, 2], stress[1, 2]).max()))
                deviator = stress - np.einsum('iie->e', stress)[None, None] * np.eye(3)[:, :, None] / 3
                equivalent = np.sqrt(1.5 * np.einsum('ije,ije->e', deviator, deviator))
                maximum = float(equivalent.max())
                if maximum > worst['max_von_mises_MPa']:
                    worst['max_von_mises_MPa'] = maximum
                    worst['peak_stress_case'] = dict(tilt_deg=angle, torque_Nmm=torque)
                    worst['peak_stress_location_mm'] = mesh.p[:, mesh.t[:, equivalent.argmax()]].mean(axis=1).tolist()
                worst['volume_p99_von_mises_MPa'] = max(worst['volume_p99_von_mises_MPa'],
                    weighted_percentile(equivalent, volumes, .99))
                nodal_displacement = displacement[basis.nodal_dofs].T
                maximum_displacement = float(np.linalg.norm(nodal_displacement, axis=1).max())
                if maximum_displacement > worst['max_displacement_mm']:
                    worst['max_displacement_mm'] = maximum_displacement
                    worst['max_displacement_case'] = dict(tilt_deg=angle, torque_Nmm=torque)
                    worst['max_displacement_location_mm'] = mesh.p[:, np.linalg.norm(nodal_displacement, axis=1).argmax()].tolist()
                worst['max_strain_energy_Nmm'] = max(worst['max_strain_energy_Nmm'],
                    float(np.einsum('ije,ije,e->', strain, stress, volumes) / 2))
        worst['nominal_strength_over_peak'] = STRENGTH_MPA / worst['max_von_mises_MPa']
        cases.append(dict(thrust_N=thrust, **worst))
    reaction_residuals = []
    for load, displacement in zip(force_vectors, solutions):
        reaction = np.zeros(basis.N)
        reaction[fixed] = (stiffness @ displacement)[fixed]
        residual = reaction[basis.nodal_dofs].T + load
        reaction_residuals.append(dict(
            force_N=np.linalg.norm(residual.sum(axis=0)).item(),
            moment_Nmm=np.linalg.norm(np.cross(mesh.p.T - pivot, residual).sum(axis=0)).item()))
    return dict(mesh_size_mm=size, nodes=int(mesh.nvertices), tetrahedra=int(mesh.nelements),
                cad_volume_mm3=exact_volume, mesh_volume_mm3=float(volumes.sum()),
                bearing_centres_mm=bearings.tolist(), thrust_fractions=fractions.tolist(),
                support_and_load_triangles={k: len(v) for k, v in surfaces.items()},
                unit_load_equilibrium_residuals=reaction_residuals,
                unit_load_response=[dict(
                    load=label,
                    max_displacement_mm=float(np.linalg.norm(u[basis.nodal_dofs], axis=0).max()),
                ) for label, u in zip(('1 N forward thrust', '1 N upward thrust', '1 Nmm servo torque'), solutions)],
                cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mesh-sizes', nargs='+', type=float, default=[2., 1., .75])
    parser.add_argument("--displacement-dir", type=Path, help="Save each mesh surface and unit displacements for loaded_tilt.py")
    args = parser.parse_args()
    cfg = json.loads((ROOT / 'cad/parts.json').read_text())
    report = dict(
        geometry='cad/backpack.step, 04_yoke_L + 04c_bearing_cap_L',
        formulation='3D linear isotropic elasticity, first-order tetrahedra',
        material=dict(name='PETG', reference='PolyLite PETG printed Z tensile data',
                      young_MPa=YOUNG_MPA, poisson=POISSON, nominal_strength_MPa=STRENGTH_MPA),
        boundary_conditions=dict(
            fixed='All displacements fixed on Z=56 mm contact faces inside the 32 x 17.2 mm beam foot socket',
            bearing_load='Area-weighted traction on current cylindrical journal seats; force and moment resultants preserved',
            bearing_reaction_centres='Midpoints of the actual STEP bearing axial envelopes',
            servo_load='Pure Y torque on the two register end faces identified from the STEP shoulders',
            bearing_cap='Perfectly bonded to yoke',
        ),
        limitations=[
            'Isotropic solid PETG using Z coupon properties; toolpaths, layer interfaces and creep are not modelled',
            'Bonded cap and fixed foot omit joint slip, screw preload and contact opening',
            'Sharp CAD edges can give mesh-dependent peak stresses',
            'Yoke submodel excludes beam, bridge, clamp, servo carrier and robot frame compliance',
            'Static sweep excludes rotor gyroscopic torque, impact and fatigue',
        ],
        meshes=[],
    )
    destination = ROOT / 'cad/analysis/structure.json'
    if args.displacement_dir:
        args.displacement_dir.mkdir(parents=True, exist_ok=True)
    balance = json.loads((ROOT / 'cad/analysis/balance.json').read_text())
    thrusts = [balance['installed_thrust_N']/2, balance['assembly_kg']*9.81*2.5/2]
    for size in args.mesh_sizes:
        if size <= 0:
            raise ValueError('Mesh sizes must be positive')
        with threadpool_limits(limits=1):
            result = analyse(cfg, size, thrusts,
                             args.displacement_dir / f"{size:g}mm.npz" if args.displacement_dir else None)
        report['meshes'].append(result)
        print(json.dumps(result), flush=True)
    destination.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
