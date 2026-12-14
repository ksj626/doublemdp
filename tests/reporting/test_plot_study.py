"""Fixed-batch probe records must reach plots independently of training losses."""
import json

import numpy as np

from scripts import plot_study


def test_delayed_diagnostic_phase_is_plotted_with_seed_means_and_zero_errors(tmp_path, monkeypatch):
    jobs = []
    for seed, error in enumerate((16., 4.)):
        output = tmp_path / f'seed_{seed}'
        output.mkdir()
        rows = [dict(phase='train', step=1, q_mean=999.),
                {'phase': 'diagnostic', 'step': 5000,
                 'diagnostics/squared_bellman_error': error, 'diagnostics/q_mean': -10.-seed},
                {'phase': 'diagnostic', 'step': 10000,
                 'diagnostics/squared_bellman_error': 0., 'diagnostics/q_mean': -5.-seed}]
        (output/'metrics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        jobs.append(dict(task='toy:test', method='fin', seed=seed, output=str(output)))
    (tmp_path/'plan.json').write_text(json.dumps({'jobs': jobs}))
    runs = plot_study.load_runs(tmp_path)
    figures = []
    monkeypatch.setattr(plot_study, 'save', lambda fig, path, rows: figures.append((fig, path)))
    plot_study.plot_diagnostics(runs, plot_study.colors_for(runs), tmp_path/'plots', 1)
    fig, path = figures[0]
    try:
        assert path.name == 'diagnostics.png'
        axes = {ax.get_ylabel(): ax for ax in fig.axes}
        error = axes['Squared Bellman error (fixed batch)']
        np.testing.assert_array_equal(error.lines[0].get_xdata(), [5000, 10000])
        np.testing.assert_allclose(error.lines[0].get_ydata(), [10., 0.])
        assert error.get_yscale() == 'linear'  # Zero error must remain visible.
        np.testing.assert_allclose(axes['Q estimate (fixed batch)'].lines[0].get_ydata(), [-10.5, -5.5])
        np.testing.assert_allclose(axes['Q estimate (training batch)'].lines[0].get_ydata(), [999.])
    finally:
        plot_study.plt.close(fig)
