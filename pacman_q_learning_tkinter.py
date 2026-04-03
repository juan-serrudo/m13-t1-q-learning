import random
import tkinter as tk


class MiniQLearningGridApp:
    def __init__(self, build_gui=True):
        # Configuracion general del tablero y posiciones iniciales.
        self.grid_rows = 5
        self.grid_cols = 5
        self.cell_size = 90
        self.grid_padding = 20

        self.initial_agent_position = (1, 1)
        self.initial_goal_position = (0, 4)
        self.initial_danger_position = (0, 0)

        # Hiperparametros de Q-Learning.
        self.alpha = 0.30
        self.gamma = 0.90
        self.epsilon = 1.00
        self.epsilon_decay = 0.985
        self.epsilon_min = 0.05
        self.max_steps_per_episode = 100

        # Recompensas. Se usa una penalizacion pequena por paso vacio para
        # favorecer rutas cortas y una penalizacion mayor si intenta salir del grid.
        self.reward_goal = 10.0
        self.reward_danger = -10.0
        self.reward_empty = -0.01
        self.reward_invalid = -0.20

        self.actions = {
            "Arriba": (0, -1),
            "Abajo": (0, 1),
            "Izquierda": (-1, 0),
            "Derecha": (1, 0),
        }
        self.action_names = list(self.actions.keys())
        self.q_table = {}
        self.random = random.Random()

        self.agent_position = self.initial_agent_position
        self.goal_position = self.initial_goal_position
        self.danger_position = self.initial_danger_position
        self.current_episode_reward = 0.0
        self.last_episode_reward = 0.0
        self.last_episode_summary = "Sin episodios completados."
        self.episodes_completed = 0
        self.total_steps = 0
        self.current_step_in_episode = 0
        self.terminal_state = False
        self.last_event = "Entorno listo."
        self.path_animation_delay = 180
        self.animation_running = False
        self.last_episode_path = [self.agent_position]
        self.visible_path = [self.agent_position]
        self.display_agent_position = self.agent_position

        self.root = None
        self.canvas = None
        self.reward_var = None
        self.info_var = None
        self.detail_var = None

        if build_gui:
            self.build_interface()
            self.refresh_view()

    def build_interface(self):
        board_width = self.grid_cols * self.cell_size
        board_height = self.grid_rows * self.cell_size

        self.root = tk.Tk()
        self.root.title("Mini Grid Q-Learning")
        self.root.configure(bg="#f0f0f0")
        self.root.resizable(False, False)

        header = tk.Label(
            self.root,
            text="Q-Learning en Grid 5x5",
            font=("Segoe UI", 16, "bold"),
            bg="#f0f0f0",
            fg="#1d1d1d",
        )
        header.pack(pady=(10, 2))

        formula = tk.Label(
            self.root,
            text="Q(s, a) <- Q(s, a) + alpha * [ r + gamma * max Q(s', a') - Q(s, a) ]",
            font=("Consolas", 10),
            bg="#f0f0f0",
            fg="#4a4a4a",
        )
        formula.pack(pady=(0, 10))

        self.canvas = tk.Canvas(
            self.root,
            width=board_width + self.grid_padding * 2,
            height=board_height + self.grid_padding * 2,
            bg="#f0f0f0",
            highlightthickness=0,
        )
        self.canvas.pack()

        self.reward_var = tk.StringVar()
        self.info_var = tk.StringVar()
        self.detail_var = tk.StringVar()

        reward_label = tk.Label(
            self.root,
            textvariable=self.reward_var,
            font=("Segoe UI", 11, "bold"),
            bg="#f0f0f0",
            fg="#1f1f1f",
        )
        reward_label.pack(pady=(10, 2))

        info_label = tk.Label(
            self.root,
            textvariable=self.info_var,
            font=("Segoe UI", 10),
            bg="#f0f0f0",
            fg="#3b3b3b",
        )
        info_label.pack()

        detail_label = tk.Label(
            self.root,
            textvariable=self.detail_var,
            font=("Segoe UI", 9),
            bg="#f0f0f0",
            fg="#5a5a5a",
        )
        detail_label.pack(pady=(0, 8))

        button_frame = tk.Frame(self.root, bg="#f0f0f0")
        button_frame.pack(pady=(0, 12))

        tk.Button(
            button_frame,
            text="Paso",
            width=12,
            command=self.step_learning,
        ).pack(side="left", padx=6)

        tk.Button(
            button_frame,
            text="Episodio rapido",
            width=14,
            command=self.run_fast_episode,
        ).pack(side="left", padx=6)

        tk.Button(
            button_frame,
            text="Reset",
            width=12,
            command=self.reset_environment_random,
        ).pack(side="left", padx=6)

    def refresh_view(self):
        if self.canvas is not None:
            self.draw_board()
            self.draw_episode_path()
            self.draw_objects()

        if self.reward_var is not None:
            self.reward_var.set(
                f"Recompensa total acumulada: {self.current_episode_reward:.2f}"
            )

        if self.info_var is not None:
            self.info_var.set(
                " | ".join(
                    [
                        self.last_event,
                        f"Ultimo episodio: {self.last_episode_summary}",
                        f"Episodios completados: {self.episodes_completed}",
                        f"Paso actual: {self.current_step_in_episode}",
                    ]
                )
            )

        if self.detail_var is not None:
            self.detail_var.set(
                " | ".join(
                    [
                        f"Epsilon: {self.epsilon:.3f}",
                        f"Agente: {self.format_position(self.agent_position)}",
                        f"Meta: {self.format_position(self.goal_position)}",
                        f"Peligro: {self.format_position(self.danger_position)}",
                    ]
                )
            )

    def draw_board(self):
        self.canvas.delete("all")

        size = self.cell_size
        start = self.grid_padding
        end_x = start + self.grid_cols * size
        end_y = start + self.grid_rows * size

        self.canvas.create_rectangle(
            start,
            start,
            end_x,
            end_y,
            fill="white",
            outline="#8b8b8b",
            width=1,
        )

        for column in range(self.grid_cols + 1):
            x = start + column * size
            self.canvas.create_line(x, start, x, end_y, fill="#6c6c6c", width=1)

        for row in range(self.grid_rows + 1):
            y = start + row * size
            self.canvas.create_line(start, y, end_x, y, fill="#6c6c6c", width=1)

    def draw_objects(self):
        self.draw_square(self.goal_position, "#11a611")
        self.draw_square(self.danger_position, "#ff1b1b")
        self.draw_agent(self.display_agent_position)

    def draw_square(self, position, color):
        left, top, right, bottom = self.cell_bounds(position)
        margin = 16
        self.canvas.create_rectangle(
            left + margin,
            top + margin,
            right - margin,
            bottom - margin,
            fill=color,
            outline=color,
        )

    def draw_agent(self, position):
        left, top, right, bottom = self.cell_bounds(position)
        margin = 24
        self.canvas.create_oval(
            left + margin,
            top + margin,
            right - margin,
            bottom - margin,
            fill="#1740ff",
            outline="#1740ff",
        )

    def draw_episode_path(self):
        if len(self.visible_path) < 2:
            return

        centers = []
        for position in self.visible_path:
            left, top, right, bottom = self.cell_bounds(position)
            centers.extend(((left + right) / 2, (top + bottom) / 2))

        self.canvas.create_line(
            *centers,
            fill="#4f77ff",
            width=3,
            dash=(5, 3),
        )

        for index, position in enumerate(self.visible_path[:-1], start=1):
            left, top, right, bottom = self.cell_bounds(position)
            cx = (left + right) / 2
            cy = (top + bottom) / 2
            self.canvas.create_oval(
                cx - 5,
                cy - 5,
                cx + 5,
                cy + 5,
                fill="#8ea8ff",
                outline="",
            )
            self.canvas.create_text(
                cx,
                cy - 14,
                text=str(index),
                fill="#2c3c7e",
                font=("Segoe UI", 8, "bold"),
            )

    def cell_bounds(self, position):
        x, y = position
        left = self.grid_padding + x * self.cell_size
        top = self.grid_padding + y * self.cell_size
        right = left + self.cell_size
        bottom = top + self.cell_size
        return left, top, right, bottom

    def format_position(self, position):
        return f"({position[0]},{position[1]})"

    def state_key(self):
        # Como Reset cambia meta y peligro, el estado incluye las tres posiciones
        # para que la Q-table siga siendo coherente entre episodios.
        return self.agent_position + self.goal_position + self.danger_position

    def ensure_state(self, state):
        if state not in self.q_table:
            self.q_table[state] = {action: 0.0 for action in self.action_names}

    def choose_action(self, state):
        self.ensure_state(state)

        if self.random.random() < self.epsilon:
            return self.random.choice(self.action_names)

        q_values = self.q_table[state]
        max_value = max(q_values.values())
        best_actions = [
            action for action, value in q_values.items() if value == max_value
        ]
        return self.random.choice(best_actions)

    def apply_action(self, action_name):
        dx, dy = self.actions[action_name]
        next_x = self.agent_position[0] + dx
        next_y = self.agent_position[1] + dy

        if not (0 <= next_x < self.grid_cols and 0 <= next_y < self.grid_rows):
            return self.agent_position, self.reward_invalid, False, "Limite del tablero"

        next_position = (next_x, next_y)

        if next_position == self.danger_position:
            return next_position, self.reward_danger, True, "Cayo en el peligro"

        if next_position == self.goal_position:
            return next_position, self.reward_goal, True, "Llego a la meta"

        return next_position, self.reward_empty, False, "Paso vacio"

    def q_learning_update(self, state, action_name, reward, next_state, done):
        self.ensure_state(state)
        self.ensure_state(next_state)

        current_q = self.q_table[state][action_name]
        next_max = 0.0 if done else max(self.q_table[next_state].values())

        # Formula solicitada por el docente:
        # Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max Q(s',a') - Q(s,a) ]
        updated_q = current_q + self.alpha * (
            reward + self.gamma * next_max - current_q
        )
        self.q_table[state][action_name] = updated_q

    def run_learning_step(self, update_visible_path=True):
        if self.terminal_state:
            self.start_new_episode(randomize_positions=True, keep_q_values=True)

        state = self.state_key()
        action_name = self.choose_action(state)
        next_position, reward, done, event = self.apply_action(action_name)

        self.agent_position = next_position
        next_state = self.state_key()
        self.q_learning_update(state, action_name, reward, next_state, done)

        self.current_episode_reward += reward
        self.current_step_in_episode += 1
        self.total_steps += 1
        self.terminal_state = done
        self.last_event = f"{action_name}: {event} ({reward:+.2f})"
        self.last_episode_path.append(self.agent_position)
        self.display_agent_position = self.agent_position
        if update_visible_path:
            self.visible_path = list(self.last_episode_path)

        if done:
            self.episodes_completed += 1
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
            self.last_episode_reward = self.current_episode_reward

        return done

    def step_learning(self):
        if self.animation_running:
            self.last_event = "Espera a que termine la animacion del episodio."
            self.refresh_view()
            return

        done = self.run_learning_step()
        if done:
            result = "meta" if self.agent_position == self.goal_position else "peligro"
            self.last_episode_summary = (
                f"{result} | recompensa {self.current_episode_reward:.2f}"
            )
            self.last_event = (
                f"Fin del episodio por {result}. Recompensa final: "
                f"{self.current_episode_reward:.2f}"
            )
        self.refresh_view()

    def run_fast_episode(self):
        if self.animation_running:
            self.last_event = "Espera a que termine la animacion del episodio."
            self.refresh_view()
            return

        if self.terminal_state:
            self.last_event = (
                "El episodio ya termino. Pulsa Reset para generar un nuevo entorno."
            )
            self.refresh_view()
            return

        while not self.terminal_state and self.current_step_in_episode < self.max_steps_per_episode:
            self.run_learning_step(update_visible_path=False)

        if not self.terminal_state:
            self.episodes_completed += 1
            self.terminal_state = True
            self.last_episode_reward = self.current_episode_reward
            self.last_episode_summary = (
                f"limite de pasos | recompensa {self.current_episode_reward:.2f}"
            )
            self.last_event = (
                "Episodio terminado por limite de pasos. "
                f"Recompensa final: {self.current_episode_reward:.2f}"
            )
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        else:
            result = "meta" if self.agent_position == self.goal_position else "peligro"
            self.last_episode_summary = (
                f"{result} | recompensa {self.current_episode_reward:.2f}"
            )
            self.last_event = (
                f"Episodio rapido finalizado. Recompensa final: "
                f"{self.current_episode_reward:.2f}"
            )

        self.visible_path = [self.last_episode_path[0]]
        self.display_agent_position = self.last_episode_path[0]
        self.refresh_view()
        if self.root is not None:
            self.root.update_idletasks()
            self.animation_running = True
            self.root.after(150, lambda: self.animate_episode_path(1))
        else:
            self.visible_path = list(self.last_episode_path)
            self.display_agent_position = self.agent_position

    def reset_environment_random(self):
        if self.animation_running:
            self.last_event = "Espera a que termine la animacion antes de usar Reset."
            self.refresh_view()
            return

        self.start_new_episode(randomize_positions=True, keep_q_values=True)
        self.last_event = (
            "Reset manual aplicado. Se generaron nuevas posiciones sin borrar la Q-table."
        )
        self.refresh_view()

    def start_new_episode(self, randomize_positions, keep_q_values):
        if not keep_q_values:
            self.q_table.clear()

        if randomize_positions:
            self.agent_position, self.goal_position, self.danger_position = (
                self.generate_random_positions()
            )
        else:
            self.agent_position = self.initial_agent_position
            self.goal_position = self.initial_goal_position
            self.danger_position = self.initial_danger_position

        self.current_episode_reward = 0.0
        self.current_step_in_episode = 0
        self.terminal_state = False
        self.last_episode_path = [self.agent_position]
        self.visible_path = [self.agent_position]
        self.display_agent_position = self.agent_position

    def generate_random_positions(self):
        positions = [(x, y) for y in range(self.grid_rows) for x in range(self.grid_cols)]
        self.random.shuffle(positions)
        agent, goal, danger = positions[:3]
        return agent, goal, danger

    def animate_episode_path(self, path_index):
        if path_index >= len(self.last_episode_path):
            self.visible_path = list(self.last_episode_path)
            self.display_agent_position = self.agent_position
            self.animation_running = False
            self.refresh_view()
            return

        self.visible_path = self.last_episode_path[: path_index + 1]
        self.display_agent_position = self.last_episode_path[path_index]
        self.refresh_view()
        self.root.after(
            self.path_animation_delay,
            lambda: self.animate_episode_path(path_index + 1),
        )

    def simulate_training(self, episode_count):
        results = []
        for _ in range(episode_count):
            self.start_new_episode(randomize_positions=True, keep_q_values=True)
            while (
                not self.terminal_state
                and self.current_step_in_episode < self.max_steps_per_episode
            ):
                self.run_learning_step()

            if not self.terminal_state:
                self.episodes_completed += 1
                self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

            results.append(self.current_episode_reward)

        return results

    def run(self):
        if self.root is not None:
            self.root.mainloop()


if __name__ == "__main__":
    app = MiniQLearningGridApp(build_gui=True)
    app.run()
