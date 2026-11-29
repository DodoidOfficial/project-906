#!/usr/bin/env bash
# Re-run a class/combo probe at the SERVED index_topk (2048), because every census probe so far ran at 64.
# This is the axis the sparse-attention split-K tuning turns on, so it is the one config axis that can add or
# remove graph nodes in the 11 MLA layers. Usage: run_topk_probe.sh <class-spec> <index-topk>
set -uo pipefail
REPO=/home/user/vllm-gfx906-mobydick
NATIVE=/home/user/vllm-native
PY=$REPO/.venv/bin/python
source ~/vllm-native-env.sh
SPEC=${1:-kda_moe}; TOPK=${2:-2048}
NAME=$(echo "$SPEC" | tr '+' '_')
IFS='+' read -r -a CLS <<< "$SPEC"
LT=""; MLP=""
for c in "${CLS[@]}"; do
  case "$c" in
    kda_dense) LT="$LT linear_attention";          MLP="$MLP dense"  ;;
    kda_moe)   LT="$LT linear_attention";          MLP="$MLP sparse" ;;
    mla_moe)   LT="$LT deepseek_sparse_attention"; MLP="$MLP sparse" ;;
    *) echo "unknown class $c"; exit 2 ;;
  esac
done
OUT=$NATIVE/capture_probe/tk${TOPK}_$NAME
rm -rf "$OUT"; mkdir -p "$OUT/tiny"
$PY $NATIVE/_glm53_tiny_model.py "$OUT/tiny" --real /llm/vllm/GLM-5.3-Flash-W4A16-MTP --real-mla-dims \
   --quant --mtp --layers ${#CLS[@]} --experts 8 --real-hidden --index-topk "$TOPK" > "$OUT/gen.log" 2>&1 || {
    echo "gen failed"; tail -5 "$OUT/gen.log"; exit 1; }
$PY - "$OUT/tiny/config.json" "$LT" "$MLP" <<'PY'
import json, sys
path, lt, mlp = sys.argv[1], sys.argv[2].split(), sys.argv[3].split()
c = json.load(open(path)); c["num_hidden_layers"] = len(lt)
c["layer_types"] = lt; c["mlp_layer_types"] = mlp
c["first_k_dense_replace"] = sum(1 for m in mlp if m == "dense")
json.dump(c, open(path, "w"), indent=1)
print("combo:", list(zip(lt, mlp)), "index_topk:", c.get("index_topk"))
PY
$PY $REPO/tools/gfx906_fence/capture_probe.py --real-hidden --tp 1 --layers ${#CLS[@]} --experts 8 \
   --gpu-blocks 256 --gmu 0.10 --min-free-ram-gib 12 --min-free-gib 3 --requests 1 \
   --deadline 900 --min-nodes 4 --out "$OUT" > "$OUT/probe.log" 2>&1
echo "=== tk${TOPK} $NAME rc=$? ==="
sed -n '/captured-graph composition/,/bill of materials/p' "$OUT/probe.log" | head -8
$PY $REPO/tools/gfx906_fence/symbolize_trace.py "$OUT/traces" --config "$OUT/tiny/config.json" \
   --layers ${#CLS[@]} --top 0 2>&1 | grep -E "target_capture:|kernel_nodes/graph" | head -4
curl -s -o /dev/null -w "port8000=%{http_code}\n" --max-time 8 http://127.0.0.1:8000/v1/models
