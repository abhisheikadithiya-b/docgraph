"""Step 4: build the directional layout graph for every rendered table.

Run (needs Step 2 output):  python scripts/03_build_graph.py --split train --max_docs 0
Options: --keep_empty  (also make nodes for empty cells; default: skip them)

Outputs:
  data/graphs/<split>.jsonl      one graph per line (edge_index, edge_type, edge_attr, ...)
  data/graphs/preview_graph.png  edges drawn on the first table (blue=right, green=down, red=header-span)
Also prints a check against the true grid (precision/recall/F1 of neighbor edges).
"""
import argparse, glob, json, math, os
from PIL import Image, ImageDraw

REL = {"RIGHT": 0, "DOWN": 1, "LEFT": 2, "UP": 3, "HEADER_SPAN": 4}
ANGLE = {0: 0.0, 1: 90.0, 2: 180.0, 3: 270.0}   # image y axis points DOWN
DELTA, DMAX, EPS = 15.0, 0.5, 0.005             # cone half-angle, max distance, align threshold


def centroid(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def adiff(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def build_graph(boxes, W, H):
    """boxes: list of [xmin,ymin,xmax,ymax] normalized. Returns list of (src, dst, rel)."""
    N = len(boxes)
    cs = [centroid(b) for b in boxes]
    edges = []

    # 1) four directional ray-casting cones: nearest neighbor inside each cone
    for i in range(N):
        best = {r: (None, 1e9) for r in ANGLE}
        for j in range(N):
            if i == j:
                continue
            dx, dy = cs[j][0] - cs[i][0], cs[j][1] - cs[i][1]
            dist = math.hypot(dx, dy)
            if dist > DMAX:
                continue
            ang = math.degrees(math.atan2(dy * H, dx * W)) % 360   # angle measured in pixel space
            # small deviation from the paper: a left/right neighbor must overlap vertically,
            # an up/down neighbor must overlap horizontally (stops diagonal links when
            # empty cells are dropped)
            y_ov = min(boxes[i][3], boxes[j][3]) - max(boxes[i][1], boxes[j][1]) > 0
            x_ov = min(boxes[i][2], boxes[j][2]) - max(boxes[i][0], boxes[j][0]) > 0
            for r, a0 in ANGLE.items():
                ok = y_ov if r in (0, 2) else x_ov
                if ok and adiff(ang, a0) <= DELTA and dist < best[r][1]:
                    best[r] = (j, dist)
        edges += [(i, j, r) for r, (j, _) in best.items() if j is not None]

    # 2) HEADER-SPAN: a node above the NEXT row band, covering >=2 nodes in different columns
    for i in range(N):
        bi = boxes[i]
        below = [j for j in range(N) if j != i and boxes[j][1] >= bi[3] - 1e-6
                 and bi[0] <= boxes[j][0] + 1e-6 and bi[2] >= boxes[j][2] - 1e-6]
        if len(below) < 2:
            continue
        top = min(boxes[j][1] for j in below)
        band = [j for j in below if boxes[j][1] <= top + 1e-6]
        xs = sorted(cs[j][0] for j in band)
        if len(band) >= 2 and xs[-1] - xs[0] > EPS:
            edges += [(i, j, REL["HEADER_SPAN"]) for j in band]
    return edges


def edge_attr(boxes, i, j):
    ci, cj = centroid(boxes[i]), centroid(boxes[j])
    wi, hi = boxes[i][2] - boxes[i][0], boxes[i][3] - boxes[i][1]
    wj, hj = boxes[j][2] - boxes[j][0], boxes[j][3] - boxes[j][1]
    dx, dy = cj[0] - ci[0], cj[1] - ci[1]
    aligned = 1.0 if (abs(dx) < EPS or abs(dy) < EPS) else 0.0
    return [round(v, 5) for v in (dx, dy, wj / wi, hj / hi, math.hypot(dx, dy), aligned)]


def true_grid_edges(nodes):
    """Expected neighbor edges from the true row/col (for checking the builder)."""
    exp = set()
    for a, na in enumerate(nodes):
        same_r = [(nb["col"], b) for b, nb in enumerate(nodes) if nb["row"] == na["row"] and b != a]
        same_c = [(nb["row"], b) for b, nb in enumerate(nodes) if nb["col"] == na["col"] and b != a]
        R = [(c, b) for c, b in same_r if c > na["col"]]
        L = [(c, b) for c, b in same_r if c < na["col"]]
        D = [(r, b) for r, b in same_c if r > na["row"]]
        U = [(r, b) for r, b in same_c if r < na["row"]]
        if R: exp.add((a, min(R)[1], REL["RIGHT"]))
        if L: exp.add((a, max(L)[1], REL["LEFT"]))
        if D: exp.add((a, min(D)[1], REL["DOWN"]))
        if U: exp.add((a, max(U)[1], REL["UP"]))
    return exp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--max_docs", type=int, default=0, help="0 = all rendered tables")
    ap.add_argument("--keep_empty", action="store_true")
    a = ap.parse_args()

    files = sorted(f for f in glob.glob(f"data/rendered/{a.split}/*.json"))
    if a.max_docs:
        files = files[:a.max_docs]
    os.makedirs("data/graphs", exist_ok=True)
    out = open(f"data/graphs/{a.split}.jsonl", "w")

    tp = fp = fn = 0
    n_nodes, n_edges, rel_count = [], [], [0] * 5
    for k, f in enumerate(files):
        m = json.load(open(f))
        nodes = [c for c in m["cells"] if a.keep_empty or not c["empty"]]
        if not nodes:
            continue
        boxes = [c["box"] for c in nodes]
        edges = build_graph(boxes, m["width"], m["height"])
        g = {"uid": m["uid"], "node_cell_ids": [c["id"] for c in nodes],
             "edge_index": [[e[0] for e in edges], [e[1] for e in edges]],
             "edge_type": [e[2] for e in edges],
             "edge_attr": [edge_attr(boxes, e[0], e[1]) for e in edges]}
        out.write(json.dumps(g) + "\n")

        n_nodes.append(len(nodes)); n_edges.append(len(edges))
        for e in edges:
            rel_count[e[2]] += 1
        found = {e for e in edges if e[2] < 4}
        exp = true_grid_edges(nodes)
        tp += len(found & exp); fp += len(found - exp); fn += len(exp - found)

        if k == 0:  # preview
            img = Image.open(f.replace(".json", ".png")).convert("RGB")
            d = ImageDraw.Draw(img)
            W, H = img.size
            cs = [centroid(b) for b in boxes]
            col = {0: "blue", 1: "green", 4: "red"}
            for (i, j, r) in edges:
                if r in col:
                    d.line([cs[i][0] * W, cs[i][1] * H, cs[j][0] * W, cs[j][1] * H], fill=col[r], width=2)
            for c in cs:
                d.ellipse([c[0] * W - 4, c[1] * H - 4, c[0] * W + 4, c[1] * H + 4], fill="black")
            img.save("data/graphs/preview_graph.png")
    out.close()

    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1); f1 = 2 * p * r / max(p + r, 1e-9)
    n = len(n_nodes)
    print(f"[{a.split}] graphs: {n} -> data/graphs/{a.split}.jsonl")
    print(f"nodes per table: avg {sum(n_nodes)/n:.1f}, max {max(n_nodes)}")
    print(f"edges per table: avg {sum(n_edges)/n:.1f}  (edges/node {sum(n_edges)/sum(n_nodes):.2f})")
    print("edge types:", {k: rel_count[v] for k, v in REL.items()})
    print(f"check vs true grid (4 directions): precision {p:.4f}  recall {r:.4f}  F1 {f1:.4f}")
    print("preview: data/graphs/preview_graph.png")


if __name__ == "__main__":
    main()
