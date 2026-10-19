Copies of the repo-level `config/*.yaml` policy files, bundled because `.Files.Get` cannot read outside the chart.
Keep in sync: `make helm-sync-config` (CI fails `make helm-check-config` if they drift).
