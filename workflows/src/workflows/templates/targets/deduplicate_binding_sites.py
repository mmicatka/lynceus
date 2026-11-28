# workflows/src/workflows/templates/targets/deduplicate_binding_sites.py


def deduplicate_binding_sites_template(
    ensemble_path: str,
    sites_file: str | None = None,
    output_path: str | None = None,
    jaccard_threshold: float = 0.5,
    consensus_fraction: float = 0.5,
    containment_threshold: float = 0.8,
    min_reference_coverage: float = 0.8,
):
    import subprocess

    cmd = [
        "deduplicate-binding-sites",
        "--ensemble",
        str(ensemble_path),
        "--jaccard-threshold",
        str(jaccard_threshold),
        "--consensus-fraction",
        str(consensus_fraction),
        "--containment-threshold",
        str(containment_threshold),
        "--min-reference-coverage",
        str(min_reference_coverage),
    ]
    if sites_file is not None:
        cmd.extend(["--sites-file", str(sites_file)])
    if output_path is not None:
        cmd.extend(["--output", str(output_path)])

    subprocess.run(cmd, check=True)
