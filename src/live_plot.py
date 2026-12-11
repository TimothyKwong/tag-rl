"""
Live viewer for training and evaluation logs. It only reads the .jsonl files, so run it in a
separate process, before, during or after a run. Refreshes every second.

Usage (from the project root):

    python -m src.live_plot --logs runs/baseline/logs
        
        Run this when training or evaluating to view the latest logs in the specified directory.
    
    python -m src.live_plot \
            --train runs/baseline/logs/training_history_202611281200.jsonl \
            --eval runs/baseline/logs/evaluation_history_202611281300.jsonl
        
        Run this view an old run, or to pin a run while newer files are being created. 
        Either flag can be used alone.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import pyqtgraph as pg
import yaml
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from src.utils.rating import payoff_roles


PANELS = [
    # (title, key pattern, per-role?)
    ("Mean episode return", "mean_episode_return_role_{i}", True),
    ("Policy loss", "ppo0_policy_loss", False),
    ("Value loss", "ppo0_value_loss", False),
    ("Entropy", "ppo0_entropy", False),
    ("Approx KL", "ppo0_approx_kl", False),
    ("Clip fraction", "ppo0_clip_frac", False),
]


ROLE_NAMES = {0: "Chaser", 1: "Runner"}
ROLE_COLORS = {0: (220, 60, 60), 1: (50, 110, 220)}
ARENA_MIN = (0.0, 0.0)   # world (x, z) of the grid's corner; set to (-5.0, -5.0) if it is centred on the origin
ARENA_CELLS = 10         # 10 x 10 cells, 1.0 each


class Tail:
    """Incrementally reads complete json lines from a growing file."""
    def __init__(self, path=None, pattern=None):
        self.path, self.pattern, self.pos, self.buf = path, pattern, 0, ""

    def read(self):
        if self.path is None and self.pattern:
            files = glob.glob(self.pattern)
            self.path = max(files, key=os.path.getmtime) if files else None
        if self.path is None or not os.path.exists(self.path):
            return []
        with open(self.path) as f:
            f.seek(self.pos)
            self.buf += f.read()
            self.pos = f.tell()
        *lines, self.buf = self.buf.split("\n")
        return [json.loads(l) for l in lines if l.strip()]


def smooth(y, w):
    y = np.asarray(y, dtype=float)
    return np.array([np.nanmean(y[max(0, i - w + 1): i + 1]) if not np.isnan(y[max(0, i - w + 1): i + 1]).all()
                     else np.nan for i in range(len(y))])


def rolling(y, w):
    y = np.asarray(y, dtype=float)
    m, s = np.full_like(y, np.nan), np.full_like(y, np.nan)
    for i in range(len(y)):
        v = y[max(0, i - w + 1): i + 1]
        v = v[~np.isnan(v)]
        if v.size:
            m[i], s[i] = v.mean(), (v.std() if v.size > 1 else 0.0)
    return m, s


class Viewer(QtWidgets.QTabWidget):
    def __init__(self, train: Tail, evl: Tail, trc: Tail, window: int, gamma: float = 0.995):
        super().__init__()
        self.setWindowTitle("Live Training / Evaluation Viewer")
        self.resize(1300, 800)
        self.train, self.evl, self.trc, self.window, self.gamma = train, evl, trc, window, gamma
        self.hist, self.eval_recs, self.trace_recs = [], [], []

        # Training tab
        tw = pg.GraphicsLayoutWidget()
        self.addTab(tw, "Training")
        self.panels = []  # (key pattern, per_role, plot, {id: (raw, smooth)})
        for n, (title, pat, per_role) in enumerate(PANELS):
            p = tw.addPlot(row=n // 3, col=n % 3, title=title)
            p.showGrid(x=True, y=True, alpha=0.3)
            p.addLegend(offset=(5, 5))
            self.panels.append((pat, per_role, p, {}))
        self.ep_plot = tw.addPlot(row=2, col=0, colspan=3, title="Episode length (decisions)")
        self.ep_plot.showGrid(x=True, y=True, alpha=0.3)
        self.ep_caught = pg.ScatterPlotItem(size=4, pen=None, brush=pg.mkBrush(220, 60, 60, 120), name="Caught")
        self.ep_timeout = pg.ScatterPlotItem(size=4, pen=None, brush=pg.mkBrush(50, 110, 220, 120), name="Timeout")
        self.ep_plot.addLegend(offset=(5, 5))
        self.ep_plot.addItem(self.ep_caught)
        self.ep_plot.addItem(self.ep_timeout)

        # Evaluation tab
        ew = pg.GraphicsLayoutWidget()
        self.addTab(ew, "Evaluation")
        # Top to bottom: payoff matrix, episode length by outcome, opponent bar (same x axis as the length plot).
        self.pay_plot = ew.addPlot(row=0, col=0, title="Payoff matrix: each cell = row's chaser score (left) | runner score (right) vs column")
        self.len_plot = ew.addPlot(row=1, col=0, title="Episode length (decisions), by outcome")
        self.strip_plot = ew.addPlot(row=2, col=0)
        for p in (self.strip_plot, self.len_plot):
            p.getAxis("left").setWidth(60)               # same left margin, so the x axes align
        self.len_plot.showGrid(x=True, y=True, alpha=0.3)
        self.len_plot.addLegend(offset=(5, 5))
        self.len_plot.setLabel("bottom", "Evaluation episode (log order)")
        self.strip_plot.hideAxis("bottom")
        self.strip_plot.getAxis("left").setStyle(showValues=False)
        self.strip_plot.getAxis("left").setTicks([[]])
        self.strip_plot.setYRange(0, 1, padding=0)
        self.strip_plot.setMouseEnabled(y=False)
        self.strip_plot.hideButtons()
        self.strip_plot.setMaximumHeight(30)
        self.strip_plot.setXLink(self.len_plot)
        self.pay_plot.setAspectLocked(True)
        self.pay_plot.invertY(True)
        self.pay_plot.setMouseEnabled(x=False, y=False)
        self.pay_plot.hideButtons()
        self.pay_img = pg.ImageItem()
        self.pay_plot.addItem(self.pay_img)
        self._pay_text, self._blocks, self._opp_color = [], [], {}
        for row, stretch in enumerate((5, 4, 1)):
            ew.ci.layout.setRowStretchFactor(row, stretch)

        # Behaviour tab: one match at a time, from the evaluation trace (both agents at every decision)
        bw = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(bw)
        top = QtWidgets.QHBoxLayout()
        self.match_box = QtWidgets.QComboBox()
        self.match_spin = QtWidgets.QSpinBox()
        self.match_count = QtWidgets.QLabel("")
        for w, stretch in ((self.match_box, 1), (QtWidgets.QLabel("Match"), 0), (self.match_spin, 0), (self.match_count, 0)):
            top.addWidget(w, stretch)
        lay.addLayout(top)
        self._follow = True        # True: keep showing the newest match of the selected matchup
        self.match_box.currentIndexChanged.connect(lambda _: self._on_matchup())
        self.match_spin.valueChanged.connect(lambda _: self._on_match())
        gw = pg.GraphicsLayoutWidget()
        lay.addWidget(gw)
        self.addTab(bw, "Behaviour")
        self.dist_plot = gw.addPlot(row=0, col=0, colspan=2, title="Distance between the agents")
        self.crit_plot = gw.addPlot(row=1, col=0, colspan=2, title="Critic value (solid) vs actual return-to-go (dashed)")
        for p in (self.dist_plot, self.crit_plot):
            p.showGrid(x=True, y=True, alpha=0.3)
            p.getAxis("left").setWidth(60)
        self.dist_plot.setLabel("left", "Distance (world units)")
        self.crit_plot.addLegend(offset=(5, 5))
        self.crit_plot.setLabel("bottom", "Decision since episode start")
        self.crit_plot.setXLink(self.dist_plot)
        self.dist_plot.hideAxis("bottom")
        self.heat = {}
        self._heat_text = []
        for col, role in enumerate((0, 1)):
            hp = gw.addPlot(row=2, col=col, title=f"{ROLE_NAMES[role]}: share of the match spent in each cell (%)")
            hp.setAspectLocked(True)
            hp.invertY(True)
            hp.hideButtons()
            img = pg.ImageItem()
            img.setColorMap(pg.colormap.get("viridis"))
            hp.addItem(img)
            self.heat[role] = (hp, img)
        for row, stretch in enumerate((2, 2, 3)):
            gw.ci.layout.setRowStretchFactor(row, stretch)

        # Hover label for all plots
        self._pay = None
        self.tab_plots = {0: [pn[2] for pn in self.panels] + [self.ep_plot],
                          1: [self.strip_plot, self.len_plot, self.pay_plot],
                          2: [self.dist_plot, self.crit_plot]}
        tw.scene().sigMouseMoved.connect(self._on_hover)
        ew.scene().sigMouseMoved.connect(self._on_hover)
        gw.scene().sigMouseMoved.connect(self._on_hover)

        self.file_label = QtWidgets.QLabel()
        self.file_label.setStyleSheet("padding: 2px 8px; color: #888;")
        self.setCornerWidget(self.file_label, QtCore.Qt.Corner.TopRightCorner)
        self.currentChanged.connect(lambda _: self._update_file_label())

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(1000)

    def _on_hover(self, pos):
        for p in self.tab_plots[self.currentIndex()]:
            if not p.sceneBoundingRect().contains(pos):
                continue
            mp = p.vb.mapSceneToView(pos)
            text = None
            if p is self.pay_plot:
                if self._pay is not None:
                    P = self._pay
                    names = P["players"]
                    i, j = int(np.floor(mp.y())), int(np.floor(mp.x()))
                    if 0 <= i < len(names) and 0 <= j < len(names):
                        def fmt(role):
                            v = P[role][i, j]
                            if np.isnan(v):
                                return "no data"
                            return f"{v:.2f}  (n={int(P['n_' + role][i, j])}, mean length {P['len_' + role][i, j]:.0f})"
                        text = f"{names[i]} vs {names[j]}\nas chaser: {fmt('chaser')}\nas runner: {fmt('runner')}"
            elif p is self.strip_plot:
                for a, b, pl, op in self._blocks:
                    if a <= mp.x() <= b:
                        text = f"{pl} vs {op}\nepisodes {int(a + 0.5)}-{int(b - 0.5)}"
                        break
            else:
                (x0, x1), (y0, y1) = p.vb.viewRange()
                best = None
                for it in p.items:
                    if not isinstance(it, (pg.PlotDataItem, pg.ScatterPlotItem)):
                        continue
                    x, y = it.getData()
                    if x is None or len(x) == 0:
                        continue
                    x, y = np.asarray(x, float), np.asarray(y, float)
                    ok = ~(np.isnan(x) | np.isnan(y))
                    if not ok.any():
                        continue
                    x, y = x[ok], y[ok]
                    d = ((x - mp.x()) / (x1 - x0)) ** 2 + ((y - mp.y()) / (y1 - y0)) ** 2
                    k = int(d.argmin())
                    if best is None or d[k] < best[0]:
                        best = (d[k], it.name() or "", x[k], y[k])
                if best and best[0] < 9e-4:   # Raise to 4e-3 for easier triggering.
                    text = f"{p.titleLabel.text}\n{best[1]}  x={best[2]:g}  y={best[3]:.4g}"
            if text:
                QtWidgets.QToolTip.showText(QtGui.QCursor.pos(), text)
            else:
                QtWidgets.QToolTip.hideText()
            return
        QtWidgets.QToolTip.hideText()

    def _update_file_label(self):
        t = (self.train, self.evl, self.trc)[self.currentIndex()]
        self.file_label.setText(os.path.basename(t.path) if t.path else "No file found.")
        self.file_label.setToolTip(t.path or "")

    def poll(self):
        new = self.train.read()
        if new:
            self.hist += new
            self.update_training()
        new = self.evl.read()
        if new:
            self.eval_recs += new
            self.update_eval()
        new = self.trc.read()
        if new:
            for r in new:
                r["pos0"], r["pos1"] = np.array(r["pos0"]), np.array(r["pos1"])
                r["dist"] = np.linalg.norm(r["pos0"] - r["pos1"], axis=1)
                for k in (0, 1):    # per agent slot: critic value and the actual discounted return-to-go
                    val, rew = r.get(f"val{k}"), r.get(f"rew{k}")
                    r[f"val{k}"] = None if val is None else np.array(val, dtype=float)
                    r[f"rtg{k}"] = None
                    if rew is not None:          # the episode end is terminal, as in training
                        g, acc = np.zeros(len(rew)), 0.0
                        for t in range(len(rew) - 1, -1, -1):
                            acc = rew[t] + self.gamma * acc
                            g[t] = acc
                        r[f"rtg{k}"] = g
            self.trace_recs += new
            labels = {f"{r['player']} vs {r['opponent']}" for r in new}
            have = {self.match_box.itemText(i) for i in range(self.match_box.count())}
            self.match_box.blockSignals(True)
            if not have:
                self.match_box.addItem("All matchups")
            for lab in sorted(labels - have):
                self.match_box.addItem(lab)
            self.match_box.blockSignals(False)
            self.update_behaviour()
        self._update_file_label()

    def update_training(self):
        x = np.array([h.get("iteration", i) for i, h in enumerate(self.hist)]) + 1
        for pat, per_role, plot, curves in self.panels:
            ids = (0, 1) if per_role else (None,)
            for i in ids:
                key = pat.format(i=i)
                y = np.array([h.get(key, np.nan) for h in self.hist], dtype=float)
                if np.isnan(y).all():
                    continue
                if i not in curves:
                    col = ROLE_COLORS[i] if per_role else (80, 80, 80)
                    name = ROLE_NAMES[i] if per_role else None
                    raw = plot.plot(pen=pg.mkPen(*col, 60))
                    lo, hi = pg.PlotCurveItem(pen=None), pg.PlotCurveItem(pen=None)
                    for item in (lo, hi, pg.FillBetweenItem(lo, hi, brush=pg.mkBrush(*col, 70))): # 70 = band alpha (0-255)
                        plot.addItem(item)
                    sm = plot.plot(pen=pg.mkPen(*col, width=2), name=name)
                    curves[i] = (raw, sm, lo, hi)
                raw, sm, lo, hi = curves[i]
                m, s = rolling(y, self.window)
                raw.setData(x, y, connect="finite")
                sm.setData(x, m, connect="finite")
                lo.setData(x, m - s, connect="finite")
                hi.setData(x, m + s, connect="finite")

        xs, ys, caught = [], [], []
        for it, h in zip(x, self.hist):
            for l, c in zip(h.get("ep_lengths", []), h.get("ep_caught", [])):
                xs.append(it + np.random.uniform(-0.3, 0.3)); ys.append(l); caught.append(c)
       
        if xs:
            xs, ys, caught = np.array(xs), np.array(ys), np.array(caught, dtype=bool)
            self.ep_caught.setData(xs[caught], ys[caught])
            self.ep_timeout.setData(xs[~caught], ys[~caught])

    def _matchup_recs(self):
        sel = self.match_box.currentText()
        return [r for r in self.trace_recs if sel == "All matchups" or f"{r['player']} vs {r['opponent']}" == sel]

    def _on_matchup(self):
        self._follow = True
        self.update_behaviour()

    def _on_match(self):
        self._follow = self.match_spin.value() >= self.match_spin.maximum()
        self.update_behaviour()

    def update_behaviour(self):
        recs = self._matchup_recs()
        n = len(recs)
        self.match_spin.blockSignals(True)
        self.match_spin.setRange(1, max(n, 1))
        if self._follow:
            self.match_spin.setValue(max(n, 1))
        self.match_spin.blockSignals(False)
        self.match_count.setText(f"of {n}")
        if not recs:
            return

        # One match: the distance between the agents, and both agents' critics
        k = self.match_spin.value()
        r = recs[k - 1]
        T = len(r["dist"])
        x = np.arange(T)
        col = (220, 60, 60) if r["caught"] else (50, 110, 220)
        self.dist_plot.clear()
        self.dist_plot.setTitle(f"Distance between the agents: {r['player']} ({ROLE_NAMES[r['role']].lower()}) vs {r['opponent']}, "
                                f"match {k}, {'caught' if r['caught'] else 'timeout'} after {T} decisions")
        self.dist_plot.plot(x, r["dist"], pen=pg.mkPen(255, 255, 255, width=2))
        self.dist_plot.plot([T - 1], [r["dist"][-1]], pen=None, symbol="o", symbolSize=9,
                            symbolBrush=pg.mkBrush(*col), symbolPen=None)
        self.crit_plot.clear()
        for slot in (0, 1):
            val = r[f"val{slot}"]
            if val is None:          # scripted opponents have no critic
                continue
            role = r["role"] if slot == 0 else 1 - r["role"]
            self.crit_plot.plot(x, val, pen=pg.mkPen(*ROLE_COLORS[role], width=2), name=f"{ROLE_NAMES[role]} critic")
            if r[f"rtg{slot}"] is not None:
                self.crit_plot.plot(x, r[f"rtg{slot}"], name=f"{ROLE_NAMES[role]} actual",
                                    pen=pg.mkPen(*ROLE_COLORS[role], width=2, style=QtCore.Qt.PenStyle.DashLine))
        self.dist_plot.setXRange(0, max(T - 1, 1), padding=0.02)

        # Position heatmaps for the selected match: share of its decisions spent in each cell
        for t in self._heat_text:
            for hp, _ in self.heat.values():
                if t.parentItem() is not None:
                    hp.removeItem(t)
        self._heat_text = []
        for role, (hp, img) in self.heat.items():
            P = r["pos0"] if r["role"] == role else r["pos1"]            # agent 1 has the other role
            cells = np.clip(np.floor(P - np.array(ARENA_MIN)).astype(int), 0, ARENA_CELLS - 1)
            H = np.zeros((ARENA_CELLS, ARENA_CELLS))
            np.add.at(H, (cells[:, 0], cells[:, 1]), 1)
            H /= len(P)
            img.setImage(H, levels=(0, max(H.max(), 1e-9)))
            img.setRect(QtCore.QRectF(ARENA_MIN[0], ARENA_MIN[1], ARENA_CELLS, ARENA_CELLS))
            hp.setRange(xRange=(ARENA_MIN[0], ARENA_MIN[0] + ARENA_CELLS), yRange=(ARENA_MIN[1], ARENA_MIN[1] + ARENA_CELLS), padding=0.02)
            for i, j in zip(*np.nonzero(H)):
                pct = 100 * H[i, j]
                t = pg.TextItem("<1" if pct < 0.5 else f"{pct:.0f}", color="w", anchor=(0.5, 0.5))
                t.setPos(ARENA_MIN[0] + i + 0.5, ARENA_MIN[1] + j + 0.5)
                hp.addItem(t)
                self._heat_text.append(t)

    def update_eval(self):
        recs = self.eval_recs
        n_rec = len(recs)
        x = np.arange(1, n_rec + 1)

        # 1) Opponent bar: consecutive episodes with the same player vs opponent form one block
        blocks, start = [], 0
        for i in range(1, n_rec + 1):
            if i == n_rec or (recs[i]["player"], recs[i]["opponent"]) != (recs[start]["player"], recs[start]["opponent"]):
                blocks.append((start + 0.5, i + 0.5, recs[start]["player"], recs[start]["opponent"]))
                start = i
        self._blocks = blocks
        self.strip_plot.clear()
        brushes = [pg.mkBrush(self._opp_color.setdefault(op, pg.intColor(len(self._opp_color), hues=8, alpha=170)))
                   for _, _, _, op in blocks]
        self.strip_plot.addItem(pg.BarGraphItem(x0=[b[0] for b in blocks], x1=[b[1] for b in blocks],
                                                y0=np.zeros(len(blocks)), y1=np.ones(len(blocks)),
                                                brushes=brushes, pen=pg.mkPen("k")))
        multi = len({b[2] for b in blocks}) > 1
        for a, b, pl, op in blocks:
            if b - a >= 0.06 * n_rec:      # label only blocks wide enough to hold it; hover shows the rest
                t = pg.TextItem(f"{pl} vs {op}" if multi else op, color="w", anchor=(0.5, 0.5))
                t.setPos((a + b) / 2, 0.5)
                self.strip_plot.addItem(t)

        # 2) Episode length by outcome
        self.len_plot.clear()
        caught = np.array([r["caught"] for r in recs], dtype=bool)
        L = np.array([r["len"] for r in recs], dtype=float)
        for mask, col, name in ((caught, (220, 60, 60), "Caught"), (~caught, (50, 110, 220), "Timeout")):
            if mask.any():
                self.len_plot.plot(x[mask], L[mask], pen=None, symbol="o", symbolSize=5, symbolPen=None,
                                   symbolBrush=pg.mkBrush(*col, 160), name=name)

        # 3) Payoff matrix: every cell is split in two, left = chaser score, right = runner score
        P = payoff_roles(recs)
        self._pay = P
        names = P["players"]
        n = len(names)
        img = np.full((n, 2 * n), np.nan)
        img[:, 0::2], img[:, 1::2] = P["chaser"], P["runner"]
        lut = pg.colormap.get("viridis").getLookupTable(0.0, 1.0, 256, alpha=True)
        rgba = lut[(np.nan_to_num(img) * 255).astype(int)].astype(np.uint8)
        rgba[np.isnan(img)] = 0                                   # no data -> transparent
        self.pay_img.setImage(rgba.transpose(1, 0, 2))            # ImageItem is [column, row]
        self.pay_img.setRect(QtCore.QRectF(0, 0, n, n))
        self.pay_plot.setRange(xRange=(0, n), yRange=(0, n), padding=0.02)
        ticks = [[(i + 0.5, p) for i, p in enumerate(names)]]
        self.pay_plot.getAxis("bottom").setTicks(ticks)
        self.pay_plot.getAxis("left").setTicks(ticks)
        for t in self._pay_text:
            self.pay_plot.removeItem(t)
        self._pay_text = []
        if n <= 10:
            for i in range(n):
                for j in range(n):
                    for k, role in enumerate(("chaser", "runner")):
                        v = P[role][i, j]
                        if not np.isnan(v):
                            t = pg.TextItem(f"{v:.2f}", color="k" if v > 0.6 else "w", anchor=(0.5, 0.5))
                            t.setPos(j + 0.25 + 0.5 * k, i + 0.5)
                            self.pay_plot.addItem(t)
                            self._pay_text.append(t)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="logs", help="dir; newest training_history_*.jsonl / evaluation_history_*.jsonl is used")
    ap.add_argument("--train", default=None)
    ap.add_argument("--eval", default=None)
    ap.add_argument("--trace", default=None)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--smooth", type=int, default=10)
    a = ap.parse_args()

    with open(a.config) as f:
        gamma = yaml.safe_load(f)["ppo"]["gamma"]

    app = pg.mkQApp("live_plot")
    v = Viewer(Tail(a.train, f"{a.logs}/training_history_*.jsonl"),
               Tail(a.eval, f"{a.logs}/evaluation_history_*.jsonl"),
               Tail(a.trace, f"{a.logs}/evaluation_trace_*.jsonl"), a.smooth, gamma)
    v.show()

    sys.exit(app.exec())