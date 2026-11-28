#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

export PYTHONPATH="$PWD/src"

mkdir -p runs

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

classes="can fabric fruit_jelly rice sheet_metal vial wallplugs walnuts"

case "${1:-status}" in
    status)
        for b in dinov2 dinov3; do
            echo "$b:"
            for c in $classes; do
                d="runs/$b/$c"

                if [ -f "$d/test_public.json" ]; then
                    s="done (trained + evaluated)"
                elif [ -f "$d/students.pt" ]; then
                    s="trained, not evaluated"
                elif [ -f "$d/last.pt" ]; then
                    s="training interrupted, will resume"
                else
                    s="-"
                fi

                [ -f "runs/$b/submission/anomaly_images_thresholded/$c/test_private_mixed/000_mixed.png" ] && s="$s, private written"

                printf "  %-12s %s\n" "$c" "$s"
            done
        done
        ;;

    dinov2|dinov3)
        b="$1"
        c="${2:?class missing: bash run.sh $1 <class>}"

        if [ "$c" = "submit" ]; then
            (
                cd "runs/$b"

                python ../../../src/MVTecAD2_public_code_utils/check_and_prepare_data_for_upload.py "$PWD/submission"

                mv submission.tar.gz "l2bt_$b.tar.gz"

                echo "upload file: runs/$b/l2bt_$b.tar.gz"
            )

        elif [ "${3:-}" = "private" ]; then
            python -m pipeline.predict --backbone "$b" --category "$c" --splits private

        else
            echo "=== $(date '+%F %T') $b / $c"

            python -m pipeline.train --backbone "$b" --category "$c"
            python -m pipeline.predict --backbone "$b" --category "$c"
            python -m pipeline.evaluate | tail -n +4
        fi
        ;;

    *)
        exit 2
        ;;
esac