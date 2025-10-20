envs/my_game_env.py
@@
-from .core.generation import generate_level
-from .core.mechanics import step_transition, WALL
-from .core.rewards import compute_reward
+from .core.generation import generate_level
+from .core.mechanics import step_transition, WALL
+from .core.rewards import compute_reward
+from .visual import render_rgb
@@
 class GridMinerEnv(gym.Env):
     metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 15}
@@
     def step(self, action):
         ns, terminated, truncated = step_transition(self.state, int(action), self.rng, self.cfg)
         r = compute_reward(self.state, action, ns, self.cfg)
         self.state = ns
         return self._obs(self.state), r, terminated, truncated, {}
 
     def _obs(self, s):
         agent = np.zeros((self.H, self.W), dtype=np.float32)
         goal = np.zeros((self.H, self.W), dtype=np.float32)
         walls = (s["grid"] == WALL).astype(np.float32)
         ay, ax = s["agent_pos"]
         gy, gx = s["goal_pos"]
         agent[ay, ax] = 1.0
         goal[gy, gx] = 1.0
         return np.stack([agent, goal, walls], axis=-1)
+
+    def render(self):
+        """Render the current state.
+
+        For 'rgb_array' mode, returns an RGB uint8 image.
+        For 'human' mode, prints a tiny ASCII grid (non-blocking).
+        """
+        mode = self.render_mode or "rgb_array"
+        if mode == "rgb_array":
+            tile = int(self.cfg.get("tile_size", 16))
+            return render_rgb(self.state, tile=tile)
+        elif mode == "human":
+            # Minimal ASCII for now to avoid GUI deps
+            grid = self.state["grid"]
+            ay, ax = self.state["agent_pos"]
+            gy, gx = self.state["goal_pos"]
+            chars = {0: ".", 1: "#", 5: "G"}
+            lines = []
+            for y in range(self.H):
+                row = []
+                for x in range(self.W):
+                    if (y, x) == (ay, ax):
+                        row.append("A")
+                    else:
+                        row.append(chars.get(int(grid[y, x]), "."))
+                lines.append("".join(row))
+            print("\\n".join(lines))
+        else:
+            raise NotImplementedError(f"Unsupported render mode: {mode}")