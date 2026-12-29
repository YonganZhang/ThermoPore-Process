# ThermoPore CPU sandbox

From the repository root, install the dependencies in requirements.txt. Verify the v1.1 archive as described in [REPRODUCE.md](../REPRODUCE.md). Keep the archive outside version control.

```bash
python sandbox/server.py --weights ThermoPore-Process-v1.1-weights.tar.gz
```

Open http://127.0.0.1:8765/ for live inference. The same local origin serves the portal, GET /health and POST /predict. Stop the process with Ctrl+C. Plain static hosting and file previews use nine previously recorded transactions. The service binds only to loopback and accepts the three bundled CIF identifiers. No uploads or arbitrary filesystem paths are accepted.

```bash
curl -fsS http://127.0.0.1:8765/health
curl -fsS http://127.0.0.1:8765/predict -H 'Content-Type: application/json' -d '{"crystal_id":"hMOF-3001056","T_K":298,"pressure_bar":[0,0.1,1,2.5]}'
```

The archive contains 37 checkpoints. This service loads the TP-98k pure CO2/N2 checkpoint only. It caches structural inputs and runs the model at each request. The supported numerical range is 250–400 K and 0–100 bar. Temperatures other than 298 K and pressures outside the measured range are extrapolations. Uptake uses mol/kg, heat uses kJ/mol. Each response includes two independently evaluated zero-pressure values and the minimum analytic derivative across both gases at zero and all requested pressures.

## Refresh the offline evidence

```bash
python sandbox/verify_live.py ThermoPore-Process-v1.1-weights.tar.gz
python sandbox/export_portal.py
python sandbox/demo.py
```

The first command uses curl against a short-lived loopback server. The second exports public summary tables and saved responses to JSON and an equivalent offline script. It checks every archived break-even crossing. The last command requires only the Python standard library. For the video handoff, place thermopore_overview.mp4 next to its poster in docs/assets, replace the poster, change data-source to src in the video tag and update the bilingual preview caption. Refresh the file manifest after replacing assets.
