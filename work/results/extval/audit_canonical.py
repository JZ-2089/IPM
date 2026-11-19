"""Recheck canonical v5 saved records; no neural retraining or manuscript edits."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent

def canonical_fd():
    folder = RESULTS / 'annulus_fd' / 'paper'
    fits = pd.read_csv(folder / 'fit_metrics.csv')
    draws = pd.read_csv(folder / 'draw_metrics.csv')
    summary = pd.read_csv(folder / 'summary.csv')
    selected = pd.read_csv(folder / 'weight_selection.csv')
    comparisons = pd.read_csv(folder / 'paired_comparisons.csv')
    settings = json.loads((folder / 'settings.json').read_text())
    metrics = [c for c in draws if c not in ('draw','model','initializations','regularization_weight')]
    max_fit_to_draw = 0.
    for (draw, model), g in fits.groupby(['draw','model']):
        target = draws[(draws.draw == draw) & (draws.model == model)].iloc[0]
        assert len(g) == (3 if model in ('data_bc','smoothness','equilibrium') else 1)
        for key in metrics:
            diff = abs(g[key].mean() - target[key])
            max_fit_to_draw = max(max_fit_to_draw, diff)
            assert np.isclose(g[key].mean(), target[key], rtol=1e-11, atol=1e-12)
    max_summary = 0.
    for model, g in draws.groupby('model'):
        target = summary[summary.model == model].iloc[0]
        assert len(g) == 10 and target.draws == 10
        for key in metrics:
            for suffix, value in [('mean',g[key].mean()),('sd',g[key].std(ddof=1))]:
                diff = abs(value-target[f'{key}_{suffix}'])
                max_summary = max(max_summary, diff)
                assert np.isclose(value, target[f'{key}_{suffix}'], rtol=1e-10, atol=1e-12)
    for (draw, model), g in selected.groupby(['draw','model']):
        chosen = g[g.selected.astype(str).str.lower() == 'true']
        assert len(chosen) == 1
        assert chosen.iloc[0].validation_rmse == g.validation_rmse.min()
        rows = fits[(fits.draw == draw) & (fits.model == model)]
        assert np.allclose(rows.regularization_weight, chosen.iloc[0].weight)
    max_comparison = 0.
    for _, row in comparisons.iterrows():
        first, second = row.comparison.split(' minus ')
        wide = draws.pivot(index='draw', columns='model', values=row.metric)
        delta = wide[first] - wide[second]
        half = t.ppf(.975,9) * delta.std(ddof=1)/np.sqrt(10)
        vals = [delta.mean(), delta.mean()-half, delta.mean()+half]
        expected = [row.mean_paired_delta, row.paired_ci95_lower, row.paired_ci95_upper]
        max_comparison = max(max_comparison, max(abs(np.asarray(vals)-expected)))
        assert np.allclose(vals,expected,rtol=1e-9,atol=1e-12)
        assert int((delta < 0).sum()) == row.draws_where_first_lower
    return dict(status='PASS_SAVED_RECORD_RECOMPUTATION', refitted=False,
                independent_observation_draws=10, neural_initializations_per_draw=3,
                weight_selection='noisy validation observations; separately per draw and regularizer',
                selected_weight_checks=20, fit_rows=len(fits), draw_rows=len(draws),
                max_fit_to_draw_difference=max_fit_to_draw, max_summary_difference=max_summary,
                max_paired_comparison_difference=max_comparison,
                architecture=settings['architecture'], epochs=settings['epochs'],
                ground_truth_fd_residual=settings['truth_fd_residual_mse'],
                summary=summary.replace({np.nan:None}).to_dict('records'),
                interpretation='Current v5 annulus evidence retained. Imported single-observation old FD benchmark is excluded; its 4.56x residual ratio is not a current result.')

def model3():
    folder = RESULTS / 'model3_fivefold'
    mapping = json.loads((folder / 'detected_constraint_mapping.json').read_text())
    fold_summary = pd.read_csv(folder / 'fold_summary.csv')
    rows=[]
    max_metric_diff=0.
    total=0
    max_physics=0.
    positive_epochs=0
    seen=[]
    for fold in range(5):
        a=pd.read_csv(folder / 'baseline' / f'fold_{fold}' / 'test_predictions.csv')
        b=pd.read_csv(folder / 'physics' / f'fold_{fold}' / 'test_predictions.csv')
        assert a.row_index.tolist()==b.row_index.tolist()
        seen += a.row_index.tolist()
        keys=[c for c in a if c.startswith('predicted::')]
        assert np.array_equal(a[keys].to_numpy(),b[keys].to_numpy())
        total+=a[keys].size
        for mode, predictions in [('baseline',a),('physics',b)]:
            metrics=pd.read_csv(folder / mode / f'fold_{fold}' / 'output_metrics.csv')
            r2values=[]
            for output in metrics.output:
                truth=predictions['true::'+output].to_numpy()
                pred=predictions['predicted::'+output].to_numpy()
                values={'r2':1-np.sum((pred-truth)**2)/np.sum((truth-truth.mean())**2),
                        'rmse':np.sqrt(np.mean((pred-truth)**2)),
                        'mae':np.mean(np.abs(pred-truth))}
                row=metrics[metrics.output==output].iloc[0]
                for name,value in values.items():
                    max_metric_diff=max(max_metric_diff,abs(value-row[name]))
                    assert np.isclose(value,row[name],rtol=1e-10,atol=1e-10)
                r2values.append(values['r2'])
            f=fold_summary[(fold_summary.fold==fold)&(fold_summary['mode']==mode)].iloc[0]
            assert np.isclose(np.mean(r2values),f.macro_r2,atol=1e-12)
            def p(key): return predictions['predicted::'+mapping[key]].to_numpy()
            rates={
                'lv_edv_esv_violation_rate':float(np.mean(p('lv_edv') < p('lv_esv'))),
                'rv_edv_esv_violation_rate':float(np.mean(p('rv_edv') < p('rv_esv'))),
                'lv_pressure_order_violation_rate':float(np.mean(p('lv_peak_pressure') < p('lv_edp'))),
                'rv_pressure_order_violation_rate':float(np.mean(p('rv_peak_pressure') < p('rv_edp'))),
                'positive_output_violation_rate':float(np.mean(predictions[['predicted::'+o for o in mapping['positive_outputs']]].to_numpy()<0)),
            }
            for key,value in rates.items(): assert np.isclose(value,f[key],atol=1e-12)
            rows.append(dict(mode=mode,fold=fold,cases=len(a),macro_r2=np.mean(r2values),**rates))
        history=pd.read_csv(folder / 'physics' / f'fold_{fold}' / 'training_history.csv')
        max_physics=max(max_physics,float(history[['train_physics_loss','validation_physics_loss']].to_numpy().max()))
        positive_epochs+=int((history.lambda_physics>0).sum())
    assert len(seen)==len(set(seen))==407 and total==8140 and max_physics==0
    pd.DataFrame(rows).to_csv(HERE/'canonical_model3_fold_recomputed.csv',index=False)
    return dict(status='PASS_SAVED_RECORD_RECOMPUTATION',refitted=False,
                cases=407,scalar_predictions_compared=total,baseline_and_physics_identical=True,
                maximum_prediction_difference=0.,maximum_recorded_physics_loss=max_physics,
                positive_penalty_weight_epochs=positive_epochs,max_metric_difference=max_metric_diff,
                fold_results=rows,
                interpretation='All implemented inequality penalties were non-binding. Zero penalty gradients explain identical paired models. Relative stroke-volume mismatch is an unpenalized diagnostic; no spatial PDE or cardiac mechanics-field claim follows.')

if __name__=='__main__':
    result=dict(model3=model3(),spatial=canonical_fd())
    (HERE/'canonical_evidence_validation.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:{q:v for q,v in row.items() if q in ('status','refitted','scalar_predictions_compared','independent_observation_draws')} for k,row in result.items()}))
