import re
import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtGui, QtWidgets

from godot_rl.core.godot_env import GodotEnv

ROLE = {0: "Chasing", 1: "Running"}  # chasing=0, running=1
TYPE = {1.0: "Player", 0.0: "Enemy"}

MAP_SHAPE = (96, 96, 3)
LIDAR_PITCH_RINGS = 16
LIDAR_RAYS = 128

_RICH_TAG_RE = re.compile(r"\[/?[a-zA-Z0-9_# =:-]+\]")


def strip_rich_tags(text: str) -> str:
    return _RICH_TAG_RE.sub("", text)



def format_print_lines(step_idx: int, obs, rewards, terminated, action, info) -> str:
    player_role_id = int(obs[0]["agents_state"][0][-2])
    enemy_role_id = int(obs[1]["agents_state"][0][-2])

    player_type_id = int(obs[0]["agents_state"][0][-1])
    enemy_type_id = int(obs[1]["agents_state"][0][-1])

    agent_0_roles = [
        f"{ROLE[int(agent_state[-2])]} ({agent_state[-2]})"
        for agent_state in obs[0]["agents_state"]
    ]
    agent_1_roles = [
        f"{ROLE[int(agent_state[-2])]} ({agent_state[-2]})"
        for agent_state in obs[1]["agents_state"]
    ]

    lines = [
        f"[bold cyan][Python] Step {step_idx + 1}:[/bold cyan]",
        f"Obs: {obs[0]['agents_state']}, Rewards: {rewards}, Terminated: {terminated}, Action: {action}",
        f"Player role: {ROLE[player_role_id]}, Enemy role: {ROLE[enemy_role_id]}",
        (
            "Agent types: "
            f"Agent 0 = {'Player' if player_type_id == 1.0 else 'Enemy'}, "
            f"Agent 1 = {'Player' if enemy_type_id == 1.0 else 'Enemy'}"
        ),
        f"Agent 0's perspective (Self vs Opponent Roles): [{', '.join(agent_0_roles)}]",
        f"Agent 1's perspective (Self vs Opponent Roles): [{', '.join(agent_1_roles)}]",
        f"Info: {info}",
    ]
    return "\n".join(lines)


class LiveSensorWindow:
    def __init__(self):
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        self.win = pg.GraphicsLayoutWidget(show=True, title="Godot RL Live Maps, 3D LiDAR & Telemetry")
        self.win.resize(1200, 950)

        # Top row: Agent 0 and Agent 1 maps
        map0_plot = self.win.addPlot(row=0, col=0, title="Agent 0 Map")
        map1_plot = self.win.addPlot(row=0, col=1, title="Agent 1 Map")
        for p in (map0_plot, map1_plot):
            p.setAspectLocked(True)
            p.invertY(True)
            p.hideAxis("left")
            p.hideAxis("bottom")
            p.setMinimumSize(320, 320)

        self.map0_img = pg.ImageItem()
        self.map1_img = pg.ImageItem()
        map0_plot.addItem(self.map0_img)
        map1_plot.addItem(self.map1_img)

        # Middle rows: Agent 0 and Agent 1 LiDAR heatmaps
        lidar0_plot = self.win.addPlot(
            row=1,
            col=0,
            colspan=2,
            title="Agent 0 - 3D LiDAR Scan (0=Hit, 1=Max Range)",
            labels={"left": "Pitch Ring", "bottom": "Azimuth Ray"},
        )
        lidar1_plot = self.win.addPlot(
            row=2,
            col=0,
            colspan=2,
            title="Agent 1 - 3D LiDAR Scan (0=Hit, 1=Max Range)",
            labels={"left": "Pitch Ring", "bottom": "Azimuth Ray"},
        )
        viridis_lut = pg.colormap.get("viridis").getLookupTable(0.0, 1.0, 256)

        self.lidar0_img = pg.ImageItem()
        self.lidar1_img = pg.ImageItem()
        for img in (self.lidar0_img, self.lidar1_img):
            img.setLookupTable(viridis_lut)
            img.setLevels([0.0, 1.0])

        lidar0_plot.addItem(self.lidar0_img)
        lidar1_plot.addItem(self.lidar1_img)

        # Bottom row: Text box inside the window displaying format_print_lines output
        self.text_box = QtWidgets.QTextEdit()
        self.text_box.setReadOnly(True)
        self.text_box.setMinimumHeight(230)
        font = QtGui.QFont("Monospace", 13)
        font.setStyleHint(QtGui.QFont.StyleHint.Monospace)
        self.text_box.setFont(font)
        self.text_box.setStyleSheet(
            "background-color: #111418; color: #e6edf3; border: 1px solid #30363d; padding: 6px;"
        )

        proxy = QtWidgets.QGraphicsProxyWidget()
        proxy.setWidget(self.text_box)
        self.win.addItem(proxy, row=3, col=0, colspan=2)

    def update(self, step_idx: int, obs, rewards, terminated, action, info, prev_obs=None, update_text: bool = True):
        try:
            m0 = np.asarray(obs[0]["map"], dtype=np.float32).reshape(MAP_SHAPE)
            m1 = np.asarray(obs[1]["map"], dtype=np.float32).reshape(MAP_SHAPE)
            self.map0_img.setImage(np.transpose(m0, (1, 0, 2)), levels=(0.0, 1.0), autoLevels=False)
            self.map1_img.setImage(np.transpose(m1, (1, 0, 2)), levels=(0.0, 1.0), autoLevels=False)
            self.map0_img.update()
            self.map1_img.update()
            self.win.repaint()
        except Exception as e:
            self.win.setWindowTitle(f"Map reshape error: {e}")

        try:
            l0 = np.asarray(obs[0]["lidar"], dtype=np.float32).reshape(LIDAR_PITCH_RINGS, LIDAR_RAYS)
            l1 = np.asarray(obs[1]["lidar"], dtype=np.float32).reshape(LIDAR_PITCH_RINGS, LIDAR_RAYS)
            self.lidar0_img.setImage(l0.T, levels=(0.0, 1.0), autoLevels=False)
            self.lidar1_img.setImage(l1.T, levels=(0.0, 1.0), autoLevels=False)
        except Exception as e:
            self.win.setWindowTitle(f"LiDAR reshape error: {e}")

        if update_text:
            formatted = format_print_lines(step_idx, obs, rewards, terminated, action, info)
            self.text_box.setPlainText(strip_rich_tags(formatted))

        self.app.processEvents()

    def close(self):
        self.win.close()


def test_godot_env():
    env = GodotEnv(
        env_path="tag.app", 
        show_window=True,   # SubViewport fails if headless.
        seed=42,
        action_repeat=10,
        speedup=5,
    )

    sensor_win = LiveSensorWindow()
    total_steps = 10000
    print_every = 100

    obs, info = env.reset()
    prev_obs = None
    rewards = [0.0, 0.0]
    terminated = [False, False]
    action = [[0, 0]]

    sensor_win.update(0, obs, rewards, terminated, action, info, prev_obs)

    try:
        for i in range(total_steps):
            action = [[*env.action_space.sample(), 0]]  # [Player, Enemy]
            prev_obs = obs
            obs, rewards, terminated, truncated, info = env.step(action)

            update_text = (i % print_every == 0) or (i == total_steps - 1)
            sensor_win.update(
                i, obs, rewards, terminated, action, info, prev_obs, update_text=update_text
            )

            if any(list(terminated) + list(truncated)):
                prev_obs = obs
                obs, info = env.reset()
                sensor_win.update(i, obs, rewards, terminated, action, info, prev_obs)
    finally:
        sensor_win.close()
        env.close()