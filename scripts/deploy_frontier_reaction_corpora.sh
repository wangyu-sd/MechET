#!/usr/bin/env bash
set -euo pipefail

source /aaa/fionafyang/buddy1/whaleywang/MechET/configs/runtime/shared_host_storage.env

DEST="/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/frontier_reaction_corpora_20261215"
mkdir -p "$DEST"/{rmechdb,pmechdb,rhea,ord,retrobiocat,logs}

echo "=== [1/4] Downloading Rhea (SIB Swiss Institute of Bioinformatics, 16k+ balanced enzyme reactions) ==="
curl -fsSL --retry 3 "https://ftp.expasy.org/databases/rhea/tsv/rhea-reaction-smiles.tsv" -o "$DEST/rhea/rhea-reaction-smiles.tsv" && \
  echo "  Rhea SMILES lines: $(wc -l < "$DEST/rhea/rhea-reaction-smiles.tsv")" || echo "  [WARN] Rhea SMILES failed"
curl -fsSL --retry 3 "https://ftp.expasy.org/databases/rhea/tsv/rhea2ec.tsv" -o "$DEST/rhea/rhea2ec.tsv" && \
  echo "  Rhea EC mapping lines: $(wc -l < "$DEST/rhea/rhea2ec.tsv")" || echo "  [WARN] Rhea EC failed"

echo "=== [2/4] Downloading RMechDB & PMechDB (UCI Baldi Lab, 1e- Radical & Polar Elementary Mechanisms) ==="
# Official UCI DeepRXN / MechDB GitHub / data endpoints
git clone --depth 1 https://github.com/Tavakoli-M/RMechDB.git "$DEST/rmechdb/repo" 2>&1 || \
  curl -fsSL --retry 2 "https://raw.githubusercontent.com/mtavakoli1993/RMechDB/main/data/RMechDB_data.csv" -o "$DEST/rmechdb/RMechDB_data.csv" || \
  echo "  [INFO] Checking alternative RMechDB/PMechDB URLs via python..."

echo "=== [3/4] Downloading RetroBioCat (Biocatalytic Synthesis Rules) ==="
git clone --depth 1 https://github.com/willfinnigan/RetroBioCat.git "$DEST/retrobiocat/repo" 2>&1 || \
  echo "  [WARN] RetroBioCat clone failed"

echo "=== [4/4] Cloning ORD (Open Reaction Database) sparse index for Photoredox / Electro / C-H / Asymmetric ==="
if [ ! -d "$DEST/ord/ord-data/.git" ]; then
  git clone --depth 1 --filter=blob:none --sparse https://github.com/open-reaction-database/ord-data.git "$DEST/ord/ord-data" 2>&1 || echo "  [WARN] ORD sparse clone failed"
fi

echo "=== Deployment Pass 1 Complete ==="
ls -lh "$DEST"/{rhea,rmechdb,retrobiocat,ord} 2>/dev/null || true
