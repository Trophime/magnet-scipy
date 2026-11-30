#!/usr/bin/env bash
# Run examples/numerical_commissioning.py for every cooling, heat correlation
# and friction model.
#
# Usage:
#   examples/numerical_commissioning_sweep.sh BASE [OPTIONS...]
#
# BASE     sweep folder; keep it short (Feel++ export paths < ~250 chars).
# OPTIONS  passed to every numerical_commissioning.py call (--magnet,
#          --current, --step, --nsteps, --model, --nonlinear, --np, --eps,
#          --tw-input, …).
#          Do not pass --wd, --stages, --cooling, --heatcorrelation, --friction.
#
# Layout:
#   BASE/<magnet>-flow_params.json        select,flow (once; skipped if present)
#   BASE/<cooling>/template/setup/        setup,mesh  (once per cooling)
#   BASE/<cooling>/<hcorr>-<friction>/    run: setup/ copied from the template,
#                                         flow params linked, run.log; with
#                                         --tw-input, one Tw_input<T>C/setup per T
#
# A combination is marked done (file "done" in its folder) once its run
# succeeds and is then skipped, so the sweep can be resumed. A failed
# combination does not stop the sweep; failures are listed at the end and in
# BASE/failed.txt.
#
# Environment (space-separated lists, default: all):
#   COOLINGS      mean grad meanH gradH gradHZ gradHZH
#   CORRELATIONS  Montgomery Dittus Colburn Silverberg
#   FRICTIONS     Constant Blasius Filonenko Colebrook Swamee
#   NP            MPI ranks, also used for the mesh partition (default: 4)
#   PY            host Python (default: magnetdb-duckdb-demo venv)
#
# Example:
#   NP=4 examples/numerical_commissioning_sweep.sh ~/runs/M23072801_sweep \
#       --magnet M23072801 --current M23072801=31000 --nonlinear --eps 1e-3

set -u -o pipefail

if [ $# -lt 1 ]; then
    sed -n '2,36p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
fi

BASE=$(realpath -m "$1")
shift
OPTS=("$@")

SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/numerical_commissioning.py"
PY=${PY:-$HOME/github/magnetdb-duckdb-demo/.venv/bin/python}
NP=${NP:-4}
COOLINGS=${COOLINGS:-"mean grad meanH gradH gradHZ gradHZH"}
CORRELATIONS=${CORRELATIONS:-"Montgomery Dittus Colburn Silverberg"}
FRICTIONS=${FRICTIONS:-"Constant Blasius Filonenko Colebrook Swamee"}

nc() {
    "$PY" "$SCRIPT" --np "$NP" "${OPTS[@]}" "$@"
}

mkdir -p "$BASE"

# 1. select + flow, shared by every combination
if compgen -G "$BASE/*-flow_params.json" >/dev/null; then
    echo "=== flow params found in $BASE, select/flow skipped"
else
    nc --wd "$BASE" --stages select,flow || { echo "select/flow failed"; exit 1; }
fi

failed=()
for cooling in $COOLINGS; do
    # 2. setup + mesh, once per cooling
    template="$BASE/$cooling/template"
    if compgen -G "$template/setup/geometries/*_p${NP}.json" >/dev/null; then
        echo "=== $cooling: meshed template found, setup/mesh skipped"
    else
        if ! nc --wd "$template" --stages setup,mesh --cooling "$cooling" --force; then
            echo "=== $cooling: setup/mesh failed, cooling skipped"
            failed+=("$cooling (setup/mesh)")
            continue
        fi
    fi

    # 3. one run per (heat correlation, friction), each in its own copy
    for hcorr in $CORRELATIONS; do
        for friction in $FRICTIONS; do
            tag="$cooling/$hcorr-$friction"
            wd="$BASE/$tag"
            if [ -f "$wd/done" ]; then
                echo "=== $tag: done, skipped"
                continue
            fi
            echo "=== $tag"
            rm -rf "$wd/setup"
            mkdir -p "$wd"
            cp -a "$template/setup" "$wd/setup"
            ln -sf "$BASE"/*-flow_params.json "$wd/"
            # --force: replace the Tw_input<T>C folders of an interrupted run
            if nc --wd "$wd" --stages run --cooling "$cooling" \
                --heatcorrelation "$hcorr" --friction "$friction" --force \
                2>&1 | tee "$wd/run.log"; then
                [[ " ${OPTS[*]} " == *" --dry-run "* ]] || touch "$wd/done"
            else
                failed+=("$tag")
            fi
        done
    done
done

if [ ${#failed[@]} -gt 0 ]; then
    printf '%s\n' "${failed[@]}" >"$BASE/failed.txt"
    echo "=== ${#failed[@]} failed (see $BASE/failed.txt):"
    printf '  %s\n' "${failed[@]}"
    exit 1
fi
echo "=== all combinations done"
