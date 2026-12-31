import unittest
from unittest import mock

import numpy as np

from spafhy import soilprofile2D
from spafhy.soilprofile2D import SoilGrid_2Dflow


def storage(gwl):
    return 3.5 + 0.2 * np.asarray(gwl)


def transmissivity(gwl):
    return np.maximum(1e-5, 5.0 * (np.asarray(gwl) + 15.0))


def capacity(gwl):
    return np.zeros_like(gwl, dtype=float) + 0.2


def rootmoist(gwl):
    return 0.3 + 0.001 * np.asarray(gwl)


def make_model(gwl, elevation, streams, lakes=None, cellwise=False, deep_id=None,
               ditch_boundary='Cauchy'):
    shape = gwl.shape
    soiltype = np.full(shape, 'soil', dtype=object)
    if deep_id is not None:
        soiltype[~np.isfinite(deep_id)] = np.nan
    if cellwise:
        def lookup(function):
            return np.full(shape, function, dtype=object)
    else:
        def lookup(function):
            return {'soil': function}

    return SoilGrid_2Dflow({
        'soiltype': soiltype,
        'deep_id': np.ones(shape) if deep_id is None else deep_id.copy(),
        'elevation': elevation.copy(),
        'streams': streams.copy(),
        'lakes': np.zeros(shape) if lakes is None else lakes.copy(),
        'deep_z': np.full(shape, 15.0),
        'ground_water_level': gwl.copy(),
        'dxy': 160.0,
        'wtso_to_gwl': lookup(lambda w: (w - 3.5) / 0.2),
        'gwl_to_wsto': lookup(storage),
        'gwl_to_Tr': lookup(transmissivity),
        'gwl_to_C': lookup(capacity),
        'gwl_to_rootmoist': lookup(rootmoist),
        'ditch_boundary': ditch_boundary,
        'stream_length': np.full(shape, 160.0),
        'stream_distance': np.full(shape, 5.0),
    })


class LakeRunoffOutputTest(unittest.TestCase):
    def test_in_domain_lake_interior_counts_as_zero_runoff(self):
        shape = (5, 5)
        gwl = np.full(shape, -0.1)
        lakes = np.zeros(shape)
        lakes[1:4, 1:4] = -0.333
        lakes[0, 0] = -0.333
        deep_id = np.ones(shape)
        deep_id[0, 0] = np.nan
        zeros = np.zeros(shape)

        for boundary, lake_flux_key in (('Cauchy', 'netflow_to_lake'),
                                        ('Dirichlet', 'netflow_to_ditch')):
            with self.subTest(boundary=boundary):
                model = make_model(gwl, zeros, zeros, lakes=lakes, deep_id=deep_id,
                                   ditch_boundary=boundary)
                results = model.run_timestep(1.0, zeros, zeros)

                self.assertGreater(results[lake_flux_key][1, 2], 0.0)
                for key in ('netflow_to_ditch', 'netflow_to_lake'):
                    self.assertEqual(results[key][2, 2], 0.0)
                    self.assertTrue(np.isnan(results[key][0, 0]))
                self.assertTrue(np.isnan(results['ground_water_level'][2, 2]))
                self.assertTrue(np.isnan(results['water_closure'][2, 2]))


class DirichletLateralFlowTest(unittest.TestCase):
    def test_fractional_step_reports_net_inflow_as_daily_rate(self):
        gwl = np.full((3, 3), -1.0)
        gwl[1, 1] = -0.5
        zeros = np.zeros_like(gwl)
        model = make_model(gwl, zeros, zeros, ditch_boundary='Dirichlet')
        dt = 0.25
        initial_storage = model.Wsto_deep.copy()

        converged, results = model._solve_step(dt, zeros, zeros, 1e-10, 50)

        self.assertTrue(converged)
        lateral_netflow = results['lateral_netflow']
        self.assertLess(lateral_netflow[1, 1], 0.0)
        self.assertGreater(lateral_netflow[1, 0], 0.0)
        # In this closed domain lateral exchange alone changes storage.
        expected = (model.Wsto_deep - initial_storage) * 1e3 / dt
        np.testing.assert_allclose(lateral_netflow, expected, atol=1e-7)


class CauchyDitchTransmissivityTest(unittest.TestCase):
    def test_minimum_five_iterations_during_and_after_spinup(self):
        shape = (3, 3)
        model = make_model(np.full(shape, -0.5), np.full(shape, 245.81), np.zeros(shape))
        model.spinup_steps = 1
        with mock.patch.object(soilprofile2D.linalg, 'spsolve',
                               wraps=soilprofile2D.linalg.spsolve) as solve:
            for _ in range(2):
                solve.reset_mock()
                model.run_timestep(1.0, np.zeros(shape), np.zeros(shape))
                self.assertEqual(solve.call_count, 5)
        self.assertEqual(model.conv99, 99)

    def test_five_iterations_do_not_override_convergence_or_budget(self):
        shape = (3, 3)
        model = make_model(np.full(shape, -0.5), np.full(shape, 245.81), np.zeros(shape))
        with mock.patch.object(soilprofile2D.linalg, 'spsolve',
                               wraps=soilprofile2D.linalg.spsolve) as solve:
            converged, _ = model._solve_step(
                1.0, np.zeros(shape), np.zeros(shape), 0.0, 5)
        self.assertFalse(converged)
        self.assertEqual(solve.call_count, 5)
        with self.assertRaisesRegex(ValueError, 'at least 5'):
            model._solve_step(1.0, np.zeros(shape), np.zeros(shape), 1e-3, 4)
        model.maxiter = 4
        with self.assertRaisesRegex(ValueError, 'at least 5'):
            model._solve_step(1.0, np.zeros(shape), np.zeros(shape), 1e-3, 5)

    def test_floor_uses_cell_transmissivity_and_conserves_water(self):
        elevation = np.full((3, 3), 245.81)
        elevation[1, 0] = 258.42
        elevation[1, 2] = 228.58
        gwl = np.full((3, 3), -15.0)
        gwl[1, 2] = 0.0
        streams = np.zeros((3, 3))
        streams[1, 1] = -0.333

        for cellwise in (False, True):
            with self.subTest(cellwise=cellwise):
                model = make_model(gwl, elevation, streams, cellwise=cellwise)
                with mock.patch.object(model, '_solve_step', wraps=model._solve_step) as solve:
                    results = model.run_timestep(1.0, np.zeros((3, 3)), np.zeros((3, 3)))

                self.assertEqual(solve.call_count, 1)
                self.assertEqual(model.conv99, 99)
                self.assertAlmostEqual(model.Tr0[1, 1], 1e-5)
                self.assertAlmostEqual(model.Tr1[1, 1], 1e-5, places=7)
                self.assertLess(model.TrE0[1, 1], 2.1e-5)
                self.assertLess(model.TrE1[1, 1], 2.1e-5)
                self.assertEqual(results['netflow_to_ditch'][1, 1], 0.0)
                self.assertGreaterEqual(results['ground_water_level'][1, 1], -15.0)
                self.assertLess(abs(results['water_closure'][1, 1]), 1e-3)
                self.assertLess(abs(np.sum(results['water_closure'])), 1e-3)
                self.assertAlmostEqual(np.sum(results['lateral_netflow']), 0.0, places=8)

    def test_at_or_below_ditch_level_uses_cell_transmissivity(self):
        elevation = np.full((3, 3), 245.81)
        streams = np.zeros((3, 3))
        streams[1, 1] = -0.333
        for center_gwl in (-1.0, -0.333):
            with self.subTest(center_gwl=center_gwl):
                gwl = np.full((3, 3), -0.1)
                gwl[1, 1] = center_gwl
                model = make_model(gwl, elevation, streams)
                model._solve_step(0.001, np.zeros((3, 3)), np.zeros((3, 3)), 1e-3, 50)

                self.assertAlmostEqual(model.Tr0[1, 1], transmissivity(center_gwl))
                self.assertAlmostEqual(model.Tr1[1, 1], transmissivity(model.gwl[1, 1]), places=5)

    def test_active_ditch_keeps_neighbour_mean_and_drains(self):
        elevation = np.full((3, 3), 245.81)
        gwl = np.full((3, 3), -0.1)
        gwl[1, 1] = -0.2
        streams = np.zeros((3, 3))
        streams[1, 1] = -0.333
        model = make_model(gwl, elevation, streams)

        converged, results = model._solve_step(
            1.0, np.zeros((3, 3)), np.zeros((3, 3)), 1e-3, 50)

        self.assertTrue(converged)
        self.assertGreater(results['ground_water_level'][1, 1], streams[1, 1])
        self.assertAlmostEqual(model.Tr0[1, 1], transmissivity(-0.1))
        self.assertAlmostEqual(model.Tr1[1, 1], np.mean([
            model.Tr1[0, 1], model.Tr1[2, 1], model.Tr1[1, 0], model.Tr1[1, 2]
        ]))
        self.assertGreater(results['netflow_to_ditch'][1, 1], 0.0)

    def test_treatment_is_frozen_until_next_substep_after_crossing(self):
        elevation = np.full((3, 3), 245.81)
        elevation[1, 2] = 228.58
        streams = np.zeros((3, 3))
        streams[1, 1] = -0.333
        for start, recharge in ((-0.2, 0.0), (-0.5, 0.1)):
            with self.subTest(start=start):
                gwl = np.full((3, 3), -0.1)
                gwl[1, 1] = start
                model = make_model(gwl, elevation, streams)
                rr = np.zeros((3, 3))
                rr[1, 1] = recharge
                converged, results = model._solve_step(
                    1.0, rr, np.zeros((3, 3)), 1e-3, 50)

                self.assertTrue(converged)
                end = results['ground_water_level'][1, 1]
                if start > streams[1, 1]:
                    self.assertLess(end, streams[1, 1])
                    self.assertAlmostEqual(model.Tr0[1, 1], transmissivity(-0.1))
                    self.assertAlmostEqual(model.Tr1[1, 1], np.mean([
                        model.Tr1[0, 1], model.Tr1[2, 1], model.Tr1[1, 0], model.Tr1[1, 2]
                    ]))
                else:
                    self.assertGreater(end, streams[1, 1])
                    self.assertAlmostEqual(model.Tr0[1, 1], transmissivity(start))
                    self.assertAlmostEqual(model.Tr1[1, 1], transmissivity(end), places=3)
                self.assertLess(abs(results['water_closure'][1, 1]), 1e-3)

                before_next = model.gwl.copy()
                converged, _ = model._solve_step(
                    0.001, np.zeros((3, 3)), np.zeros((3, 3)), 1e-3, 50)
                self.assertTrue(converged)
                if start > streams[1, 1]:
                    self.assertAlmostEqual(model.Tr0[1, 1], transmissivity(before_next[1, 1]))
                else:
                    self.assertAlmostEqual(model.Tr0[1, 1], np.mean([
                        model.Tr0[0, 1], model.Tr0[2, 1], model.Tr0[1, 0], model.Tr0[1, 2]
                    ]))

    def test_threshold_oscillation_converges_with_frozen_treatment(self):
        shape = (3, 3)
        elevation = np.full(shape, 245.81)
        gwl = np.full(shape, -0.4)
        gwl[1, 1] = -0.334
        streams = np.zeros(shape)
        streams[1, 1] = -0.333
        model = make_model(gwl, elevation, streams)
        model.dxy = 20.0
        model.picard_relax = 0.7
        model.soiltype[1, 1] = 'ditch'
        for attr in ('gwl_to_wsto', 'gwl_to_C', 'gwl_to_rootmoist'):
            functions = getattr(model, attr)
            functions['ditch'] = functions['soil']
        model.gwl_to_Tr = {
            'soil': lambda h: np.full_like(h, 10.0),
            'ditch': lambda h: np.full_like(h, 0.001),
        }
        rr = np.zeros(shape)
        rr[1, 1] = 0.0005

        converged, results = model._solve_step(1.0, rr, np.zeros(shape), 1e-3, 50)

        self.assertTrue(converged)
        self.assertGreater(results['ground_water_level'][1, 1], streams[1, 1])
        self.assertAlmostEqual(model.Tr0[1, 1], 0.001)
        self.assertAlmostEqual(model.Tr1[1, 1], 0.001)
        self.assertLess(abs(results['water_closure'][1, 1]), 0.1)
        self.assertAlmostEqual(np.sum(results['lateral_netflow']), 0.0, places=8)

    def test_lake_transmissivity_still_uses_neighbour_mean(self):
        elevation = np.full((3, 3), 245.81)
        gwl = np.full((3, 3), -0.1)
        gwl[1, 1] = -15.0
        lakes = np.zeros((3, 3))
        lakes[1, 1] = -0.333
        model = make_model(gwl, elevation, np.zeros((3, 3)), lakes=lakes)

        model._solve_step(1.0, np.zeros((3, 3)), np.zeros((3, 3)), 1e-3, 50)

        self.assertAlmostEqual(model.Tr0[1, 1], transmissivity(-0.1))
        self.assertAlmostEqual(model.Tr1[1, 1], np.mean([
            model.Tr1[0, 1], model.Tr1[2, 1], model.Tr1[1, 0], model.Tr1[1, 2]
        ]))

    def test_boundary_means_use_current_values_and_eligible_neighbours(self):
        shape = (5, 5)
        elevation = np.full(shape, 245.81)
        gwl = np.full(shape, -0.1)
        gwl[1, 1] = -1.0
        streams = np.zeros(shape)
        streams[1, 2] = streams[4, 4] = -0.333
        lakes = np.zeros(shape)
        lakes[1, 1] = -0.333
        deep_id = np.ones(shape)
        deep_id[0, 2] = deep_id[3, 4] = deep_id[4, 3] = np.nan
        gwl[~np.isfinite(deep_id)] = np.nan
        model = make_model(gwl, elevation, streams, lakes=lakes, deep_id=deep_id)

        model._solve_step(0.001, np.zeros(shape), np.zeros(shape), 1e-3, 50)

        for tr in (model.Tr0, model.Tr1):
            with self.subTest(array=tr is model.Tr0):
                self.assertAlmostEqual(tr[1, 1], np.mean([
                    tr[0, 1], tr[2, 1], tr[1, 0], transmissivity(-0.1)
                ]), places=3)
                self.assertAlmostEqual(tr[1, 2], np.mean([
                    tr[2, 2], tr[1, 1], tr[1, 3]
                ]))
        self.assertAlmostEqual(model.Tr0[4, 4], transmissivity(-0.1))
        self.assertAlmostEqual(model.Tr1[4, 4], transmissivity(model.gwl[4, 4]), places=3)


if __name__ == '__main__':
    unittest.main()
