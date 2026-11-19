# Synthetic annulus benchmark

This independent reconstruction follows the geometry, sample counts, elastic constants, and regularization search range reported in the submitted Methods. The original benchmark code and ground-truth field were unavailable in the experiment package. The radii, boundary values, architecture, optimizer and seed scheme below define the reconstructed experiment. The new measurements apply to this reconstruction.

The annulus has radii 0.42 and 0.86, sampled on a 48 × 48 uniform grid over [−1, 1]² with spacing 2/47. Its 972 grid points include 732 complete 3 × 3 stencils and 240 boundary pixels without complete stencils. The zero-body-force, plane-strain linear-elastic Dirichlet problem prescribes outward radial displacements 0.085 and 0.01 at the two circles. The analytical displacement is radial, with magnitude Ar + B/r, where A = (uₒrₒ − uᵢrᵢ)/(rₒ² − rᵢ²) and B = uᵢrᵢ − Arᵢ². These choices use dimensionless synthetic units. Both Lamé constants (λ = 1.0, μ = 0.6) are supplied to the finite-difference penalty. The homogeneous radial displacement solution satisfies the governing equation for those constants and supplies no material-identification test. It also satisfies the component-wise Laplace equation in the continuum.

For each of ten seeded draws, 60 complete-stencil interior sites are sampled uniformly without replacement. Each observed displacement component receives independent, zero-mean Gaussian noise with SD 0.00420959, equal to 10% of the full-mask vector displacement RMS. The first 45 sites are used for fitting and the remaining 15 for weight selection. Two circles sampled at 64 equally spaced angles each provide exact displacement boundary values for the neural models and the boundary-assisted thin-plate spline. These continuous-circle sites differ from the boundary pixels used for field error evaluation.

The paired neural models share a 2–64–64–2 MLP with tanh activations, PyTorch linear-layer default initialization, and the two-component displacement scaled by 0.085. The data and boundary losses are means of squared vector errors, each with weight 1. Full-batch Adam runs for 800 epochs, with cosine decay from learning rate 0.003 toward 0.0003. The two spatial penalties use, respectively, the discrete component-wise Laplacian and the zero-force linear-elastic equilibrium residual μΔu + (λ + μ)∇(∇·u). Both are mean squared vector magnitudes on the same 732 complete stencils. Centered second differences and the four diagonal neighbors approximate the second and mixed derivatives. For each penalty and draw, the weight with lowest displacement RMSE on the 15 noisy validation observations is selected from 10⁻⁶, 10⁻⁵, 10⁻⁴ and 10⁻³ at a fixed tuning initialization, independently of the three reported paired evaluation initializations. The baselines are the zero field, an exact thin-plate spline on the 45 noisy fit sites, and the same spline with the 128 supplied boundary values.

Field RMSE is the square root of the pointwise mean squared Euclidean displacement error. The relative measure divides by the RMS magnitude of the truth in the corresponding region. The mean squared mechanical residual uses raw displacement and both residual components on the 732 interior stencils for every method and the truth. This discretization produces a small positive reference residual even for the exact continuum solution. A low residual does not establish agreement with the observed displacement or boundary conditions, as the zero field illustrates.

For each neural model and draw, metrics are first averaged over the three initializations. Aggregate SDs summarize the ten independent observation/noise draws. Paired intervals use a two-sided t interval for the mean of ten draw-level differences. The selected draw and initialization for the shared-scale illustrations are fixed at draw 0 and seed 60320.

| Model | Full-mask RMSE | Interior RMSE | Boundary RMSE | Relative full-mask RMSE (%) | Mean squared FD residual |
|---|---:|---:|---:|---:|---:|
| Zero | 0.042096 ± 0 | 0.040403 ± 0 | 0.046883 ± 0 | 100.000 ± 0 | 0 ± 0 |
| Thin-plate spline, observations | 0.010306 ± 0.001921 | 0.007972 ± 0.001473 | 0.015363 ± 0.002939 | 24.482 ± 4.563 | 6.68313 ± 1.10179 |
| Thin-plate spline, observations and boundary | 0.004692 ± 0.000498 | 0.005222 ± 0.000557 | 0.002443 ± 0.000288 | 11.147 ± 1.184 | 6.69435 ± 1.27905 |
| MLP, data and boundary | 0.003247 ± 0.000261 | 0.003384 ± 0.000337 | 0.002766 ± 0.000212 | 7.714 ± 0.619 | 1.05790 ± 0.14346 |
| MLP, Laplacian | 0.001512 ± 0.000190 | 0.001404 ± 0.000210 | 0.001795 ± 0.000170 | 3.592 ± 0.450 | 0.13427 ± 0.01063 |
| MLP, equilibrium | 0.001814 ± 0.000185 | 0.001729 ± 0.000241 | 0.002031 ± 0.000225 | 4.310 ± 0.439 | 0.14509 ± 0.08365 |

The analytical truth has a mean squared FD residual of 4.4624 × 10⁻⁵. Both spatial penalties decreased field RMSE and residual relative to the unregularized MLP on every draw. The equilibrium penalty decreased residual by a factor of 7.29 relative to the unregularized MLP, from 1.05790 to 0.14509. Compared with Laplacian smoothing, equilibrium had higher full-mask RMSE in all ten draws (paired mean difference 0.0003020, 95% CI [0.0002320, 0.0003720]). Its residual was lower in four draws, and the paired residual difference had a 95% CI spanning zero (mean difference 0.01082, 95% CI [−0.04760, 0.06923]). Laplacian smoothing selected 10⁻³ for all ten draws, the top of the prespecified search range, and the equilibrium penalty selected 10⁻⁴ in six and 10⁻³ in four.

`paper/settings.json` records the numeric specification and software versions. `paper/summary.csv` and `paper/paired_comparisons.csv` contain the aggregate results. `paper/draw_metrics.csv`, `paper/fit_metrics.csv`, `paper/weight_selection.csv`, `paper/noisy_observations.csv`, and `paper/fields.npz` give all reporting inputs. `paper/annulus_manuscript.png` contains the truth and all three neural models. The companion `paper/annulus_example.png` also includes the zero and spline baselines.

The paper run and saved-field verification completed successfully. The paper run took 200.7 seconds on a Windows CPU. Its output is preserved in `paper.log`.

Run from the project root with the experiment virtual environment and one numerical-library thread per worker:

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:MPLCONFIGDIR = Join-Path (Get-Location) 'work\results\_runtime\mplconfig'
$env:TEMP = Join-Path (Get-Location) 'work\results\_runtime\tmp'
$env:TMP = $env:TEMP
.\work\results\_runtime\venv\Scripts\python.exe work/results/annulus_fd/run_annulus_fd.py --draws 10 --inits 3 --epochs 800 --jobs 3 --output work/results/annulus_fd/paper
.\work\results\_runtime\venv\Scripts\python.exe work/results/annulus_fd/verify_and_plot_results.py
```
