import random
import tkinter as tk


class PacmanQLearningApp:
    def __init__(self, build_gui=True, auto_train=True):
        # Variables principales configurables
        self.rows = 12
        self.cols = 12
        self.cell_size = 52
        self.margin = 70
        self.canvas_width = self.margin * 2 + self.cols * self.cell_size
        self.canvas_height = self.margin * 2 + self.rows * self.cell_size + 80

        self.start_coord = ("B", 2)
        self.goal_coord = ("F", 7)
        self.trap_coord = ("G", 4)

        self.episodes = 2200
        self.alpha = 0.25
        self.gamma = 0.92
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.min_epsilon = 0.05

        self.step_penalty = -1
        self.wall_penalty = -6
        self.goal_reward = 140
        self.trap_penalty = -120
        self.max_steps_per_episode = self.rows * self.cols * 4

        self.actions = [
            ("Arriba", (0, 1)),
            ("Abajo", (0, -1)),
            ("Izquierda", (-1, 0)),
            ("Derecha", (1, 0)),
        ]
        self.heading_angles = {
            "up": (120, 300),
            "down": (300, 300),
            "left": (210, 300),
            "right": (30, 300),
        }

        self.start_state = self.coord_to_state(self.start_coord)
        self.goal_state = self.coord_to_state(self.goal_coord)
        self.trap_state = self.coord_to_state(self.trap_coord)

        self.horizontal_walls = []
        self.vertical_walls = []
        self.blocked_transitions = set()
        self.q_table = {}
        self.best_path = []
        self.best_path_actions = []
        self.training_history = []
        self.current_heading = "right"
        self.auto_train = auto_train

        self.root = None
        self.canvas = None
        self.status_var = None
        self.episode_var = None
        self.route_var = None
        self.path_overlay_ids = []
        self.pacman_ids = []

        random.seed(7)
        self.build_obstacles()
        self.reset_q_table()

        if build_gui:
            self.create_gui()
            self.draw_scene()
            if self.auto_train:
                self.root.after(300, self.train_and_display)

    def coord_to_state(self, coord):
        letter, number = coord
        return ord(letter.upper()) - 65, number - 1

    def state_to_coord(self, state):
        x, y = state
        return f"{chr(65 + x)},{y + 1}"

    def create_gui(self):
        self.root = tk.Tk()
        self.root.title("Navegacion en GRID - Disena el camino seguro para PAC-MAN")
        self.root.configure(bg="#071a34")

        self.status_var = tk.StringVar(
            value="Supuesto: los muros son una aproximacion razonable de la imagen del docente."
        )
        self.episode_var = tk.StringVar(value="Episodios: pendientes")
        self.route_var = tk.StringVar(value="Ruta final: pendiente")

        title = tk.Label(
            self.root,
            text="Navegacion en GRID | Disena el camino seguro para PAC-MAN",
            font=("Segoe UI", 16, "bold"),
            fg="#f2f6ff",
            bg="#071a34",
        )
        title.pack(pady=(12, 6))

        subtitle = tk.Label(
            self.root,
            text="Evita la trampa, encuentra la comida | Inicio: (B,2) | Meta: (F,7) | Trampa: (G,4)",
            font=("Segoe UI", 11),
            fg="#b9d8ff",
            bg="#071a34",
        )
        subtitle.pack()

        self.canvas = tk.Canvas(
            self.root,
            width=self.canvas_width,
            height=self.canvas_height,
            bg="#091f3e",
            highlightthickness=0,
        )
        self.canvas.pack(padx=16, pady=16)

        info_frame = tk.Frame(self.root, bg="#071a34")
        info_frame.pack(fill="x", padx=16, pady=(0, 14))

        tk.Label(
            info_frame,
            textvariable=self.status_var,
            font=("Consolas", 10),
            fg="#f7f0a2",
            bg="#071a34",
            anchor="w",
            justify="left",
        ).pack(fill="x")

        tk.Label(
            info_frame,
            textvariable=self.episode_var,
            font=("Consolas", 10),
            fg="#7df0b6",
            bg="#071a34",
            anchor="w",
        ).pack(fill="x", pady=(4, 0))

        tk.Label(
            info_frame,
            textvariable=self.route_var,
            font=("Consolas", 10),
            fg="#ffdf6b",
            bg="#071a34",
            anchor="w",
            justify="left",
        ).pack(fill="x", pady=(4, 8))

        button_frame = tk.Frame(info_frame, bg="#071a34")
        button_frame.pack(fill="x")

        tk.Button(
            button_frame,
            text="Entrenar de nuevo",
            command=self.train_and_display,
            bg="#1b4d8f",
            fg="white",
            relief="flat",
            padx=14,
            pady=6,
        ).pack(side="left", padx=(0, 8))

        tk.Button(
            button_frame,
            text="Animar ruta",
            command=self.animate_best_path,
            bg="#0b7d63",
            fg="white",
            relief="flat",
            padx=14,
            pady=6,
        ).pack(side="left")

    def add_vertical_wall(self, x_line, y_start, y_end):
        self.vertical_walls.append((x_line, y_start, y_end))
        for y in range(y_start, y_end):
            left = (x_line - 1, y)
            right = (x_line, y)
            if self.is_inside(left) and self.is_inside(right):
                self.blocked_transitions.add(frozenset((left, right)))

    def add_horizontal_wall(self, y_line, x_start, x_end):
        self.horizontal_walls.append((y_line, x_start, x_end))
        for x in range(x_start, x_end):
            bottom = (x, y_line - 1)
            top = (x, y_line)
            if self.is_inside(bottom) and self.is_inside(top):
                self.blocked_transitions.add(frozenset((bottom, top)))

    def build_obstacles(self):
        # Muros aproximados a la distribucion del ejemplo del docente.
        self.add_vertical_wall(2, 0, 2)
        self.add_vertical_wall(2, 5, 7)
        self.add_vertical_wall(2, 9, 12)
        self.add_vertical_wall(3, 2, 4)
        self.add_vertical_wall(6, 0, 2)
        self.add_vertical_wall(6, 10, 12)
        self.add_vertical_wall(7, 0, 3)
        self.add_vertical_wall(9, 10, 11)
        self.add_vertical_wall(10, 0, 2)
        self.add_vertical_wall(10, 3, 6)
        self.add_vertical_wall(10, 7, 12)

        self.add_horizontal_wall(1, 3, 6)
        self.add_horizontal_wall(1, 7, 10)
        self.add_horizontal_wall(2, 7, 9)
        self.add_horizontal_wall(3, 2, 3)
        self.add_horizontal_wall(3, 7, 10)
        self.add_horizontal_wall(5, 0, 1)
        self.add_horizontal_wall(5, 2, 6)
        self.add_horizontal_wall(5, 9, 12)
        self.add_horizontal_wall(7, 0, 4)
        self.add_horizontal_wall(7, 9, 12)
        self.add_horizontal_wall(8, 3, 4)
        self.add_horizontal_wall(8, 9, 10)
        self.add_horizontal_wall(9, 6, 9)
        self.add_horizontal_wall(9, 10, 12)
        self.add_horizontal_wall(10, 2, 9)
        self.add_horizontal_wall(11, 8, 9)

    def reset_q_table(self):
        self.q_table = {
            (x, y): [0.0 for _ in self.actions]
            for x in range(self.cols)
            for y in range(self.rows)
        }

    def is_inside(self, state):
        x, y = state
        return 0 <= x < self.cols and 0 <= y < self.rows

    def is_terminal(self, state):
        return state == self.goal_state or state == self.trap_state

    def canvas_box_for_state(self, state):
        x, y = state
        left = self.margin + x * self.cell_size
        top = self.margin + (self.rows - 1 - y) * self.cell_size
        right = left + self.cell_size
        bottom = top + self.cell_size
        return left, top, right, bottom

    def center_for_state(self, state):
        left, top, right, bottom = self.canvas_box_for_state(state)
        return (left + right) / 2, (top + bottom) / 2

    def move_result(self, state, action_index):
        dx, dy = self.actions[action_index][1]
        candidate = (state[0] + dx, state[1] + dy)

        if not self.is_inside(candidate):
            return state, self.wall_penalty, False

        if frozenset((state, candidate)) in self.blocked_transitions:
            return state, self.wall_penalty, False

        if candidate == self.trap_state:
            return candidate, self.trap_penalty, True

        if candidate == self.goal_state:
            return candidate, self.goal_reward, True

        return candidate, self.step_penalty, False

    def choose_action(self, state, epsilon):
        if random.random() < epsilon:
            return random.randrange(len(self.actions))

        values = self.q_table[state]
        best_value = max(values)
        best_actions = [
            index for index, value in enumerate(values) if value == best_value
        ]
        return random.choice(best_actions)

    def train_agent(self):
        self.reset_q_table()
        epsilon = self.epsilon
        self.training_history = []

        for episode in range(1, self.episodes + 1):
            state = self.start_state
            total_reward = 0

            for _ in range(self.max_steps_per_episode):
                action = self.choose_action(state, epsilon)
                next_state, reward, done = self.move_result(state, action)

                current_q = self.q_table[state][action]
                next_max = 0 if done else max(self.q_table[next_state])
                updated_q = current_q + self.alpha * (
                    reward + self.gamma * next_max - current_q
                )
                self.q_table[state][action] = updated_q

                state = next_state
                total_reward += reward

                if done:
                    break

            epsilon = max(self.min_epsilon, epsilon * self.epsilon_decay)

            if episode % 100 == 0 or episode == 1 or episode == self.episodes:
                self.training_history.append((episode, total_reward, round(epsilon, 4)))

        self.best_path, self.best_path_actions = self.extract_best_path()
        return self.best_path

    def extract_best_path(self):
        state = self.start_state
        path = [state]
        path_actions = []
        visited = set()

        for _ in range(self.max_steps_per_episode):
            if state == self.goal_state:
                break

            ranked_actions = sorted(
                range(len(self.actions)),
                key=lambda index: self.q_table[state][index],
                reverse=True,
            )

            chosen_action = None
            chosen_next_state = state

            for action in ranked_actions:
                next_state, _, _ = self.move_result(state, action)
                if next_state == state:
                    continue
                if (state, next_state) in visited:
                    continue
                chosen_action = action
                chosen_next_state = next_state
                break

            if chosen_action is None:
                for action in ranked_actions:
                    next_state, _, _ = self.move_result(state, action)
                    if next_state != state:
                        chosen_action = action
                        chosen_next_state = next_state
                        break

            if chosen_action is None:
                break

            visited.add((state, chosen_next_state))
            path_actions.append(chosen_action)
            path.append(chosen_next_state)
            state = chosen_next_state

            if state == self.trap_state:
                break

        return path, path_actions

    def draw_scene(self):
        if self.canvas is None:
            return

        self.canvas.delete("all")
        self.draw_background()
        self.draw_grid()
        self.draw_axis_labels()
        self.draw_obstacles()
        self.draw_goal()
        self.draw_trap()
        if self.best_path:
            self.draw_path(self.best_path)
        self.draw_pacman(self.start_state, self.current_heading)
        self.draw_footer()

    def draw_background(self):
        self.canvas.create_rectangle(
            15,
            15,
            self.canvas_width - 15,
            self.canvas_height - 15,
            outline="#45d4ff",
            width=2,
        )
        self.canvas.create_text(
            self.canvas_width / 2,
            28,
            text="TAREA DE IA: NAVEGACION EN GRID",
            fill="#f4f7ff",
            font=("Segoe UI", 22, "bold"),
        )
        self.canvas.create_text(
            self.canvas_width / 2,
            60,
            text='"Disena el camino seguro para PAC-MAN"',
            fill="#8cf3ff",
            font=("Segoe UI", 16, "bold"),
        )
        self.canvas.create_text(
            self.canvas_width / 2,
            85,
            text="(Evita la trampa, encuentra la comida)",
            fill="#dce6ff",
            font=("Segoe UI", 13, "bold"),
        )

    def draw_grid(self):
        left = self.margin
        top = self.margin
        right = left + self.cols * self.cell_size
        bottom = top + self.rows * self.cell_size

        self.canvas.create_rectangle(
            left,
            top,
            right,
            bottom,
            outline="#3cd4ff",
            width=3,
        )

        for column in range(1, self.cols):
            x = left + column * self.cell_size
            self.canvas.create_line(x, top, x, bottom, fill="#2c8fb8", width=1)

        for row in range(1, self.rows):
            y = top + row * self.cell_size
            self.canvas.create_line(left, y, right, y, fill="#2c8fb8", width=1)

    def draw_axis_labels(self):
        left = self.margin
        top = self.margin
        bottom = top + self.rows * self.cell_size

        for x in range(self.cols):
            label_x = left + x * self.cell_size + self.cell_size / 2
            self.canvas.create_text(
                label_x,
                bottom + 22,
                text=chr(65 + x),
                fill="#9ceef3",
                font=("Segoe UI", 15, "bold"),
            )

        for y in range(self.rows):
            label_y = top + (self.rows - 1 - y) * self.cell_size + self.cell_size / 2
            self.canvas.create_text(
                left - 20,
                label_y,
                text=str(y + 1),
                fill="#9ceef3",
                font=("Segoe UI", 15, "bold"),
            )

    def draw_obstacles(self):
        for x_line, y_start, y_end in self.vertical_walls:
            x = self.margin + x_line * self.cell_size
            y1 = self.margin + (self.rows - y_end) * self.cell_size
            y2 = self.margin + (self.rows - y_start) * self.cell_size
            self.canvas.create_line(x, y1, x, y2, fill="#2457dd", width=12)
            self.canvas.create_line(x, y1, x, y2, fill="#4cc7ff", width=4)

        for y_line, x_start, x_end in self.horizontal_walls:
            y = self.margin + (self.rows - y_line) * self.cell_size
            x1 = self.margin + x_start * self.cell_size
            x2 = self.margin + x_end * self.cell_size
            self.canvas.create_line(x1, y, x2, y, fill="#2457dd", width=12)
            self.canvas.create_line(x1, y, x2, y, fill="#4cc7ff", width=4)

    def draw_goal(self):
        left, top, right, bottom = self.canvas_box_for_state(self.goal_state)
        padding = 12
        self.canvas.create_oval(
            left + padding - 6,
            top + padding - 6,
            right - padding + 6,
            bottom - padding + 6,
            outline="#6aff9b",
            width=3,
        )
        self.canvas.create_oval(
            left + padding,
            top + padding,
            right - padding,
            bottom - padding,
            fill="#47e84d",
            outline="#ccff8e",
            width=2,
        )
        cx, cy = self.center_for_state(self.goal_state)
        self.canvas.create_text(
            cx,
            cy - 26,
            text="META",
            fill="#b9ffbd",
            font=("Segoe UI", 10, "bold"),
        )

    def draw_trap(self):
        left, top, right, bottom = self.canvas_box_for_state(self.trap_state)
        margin = 10
        spike = 7
        points = [
            left + margin,
            top + margin,
            left + 22,
            top + margin - spike,
            (left + right) / 2,
            top + margin,
            right - 22,
            top + margin - spike,
            right - margin,
            top + margin,
            right + spike,
            top + 22,
            right - margin,
            (top + bottom) / 2,
            right + spike,
            bottom - 22,
            right - margin,
            bottom - margin,
            right - 22,
            bottom + spike - margin,
            (left + right) / 2,
            bottom - margin,
            left + 22,
            bottom + spike - margin,
            left + margin,
            bottom - margin,
            left - spike + margin,
            bottom - 22,
            left + margin,
            (top + bottom) / 2,
            left - spike + margin,
            top + 22,
        ]
        self.canvas.create_polygon(
            points,
            fill="#ff5252",
            outline="#ffd0d0",
            width=2,
        )

        square = (
            left + 14,
            top + 14,
            right - 14,
            bottom - 14,
        )
        self.canvas.create_rectangle(
            *square,
            fill="#d7191c",
            outline="#ffe0e0",
            width=2,
        )

        triangle = [
            (left + right) / 2,
            top + 21,
            right - 23,
            bottom - 20,
            left + 23,
            bottom - 20,
        ]
        self.canvas.create_polygon(
            triangle,
            fill="#ffb1a9",
            outline="#76161a",
            width=2,
        )

        cx, cy = self.center_for_state(self.trap_state)
        self.canvas.create_text(
            cx,
            cy + 6,
            text="X",
            fill="#5a0a10",
            font=("Segoe UI", 16, "bold"),
        )
        self.canvas.create_text(
            cx,
            cy - 30,
            text="TRAMPA",
            fill="#ffc4c4",
            font=("Segoe UI", 10, "bold"),
        )

    def draw_pacman(self, state, heading="right"):
        if self.canvas is None:
            return

        for item in self.pacman_ids:
            self.canvas.delete(item)
        self.pacman_ids.clear()

        left, top, right, bottom = self.canvas_box_for_state(state)
        padding = 12
        start_angle, extent = self.heading_angles[heading]
        pacman = self.canvas.create_arc(
            left + padding,
            top + padding,
            right - padding,
            bottom - padding,
            start=start_angle,
            extent=extent,
            fill="#ffd83a",
            outline="#f2b400",
            width=2,
            style=tk.PIESLICE,
        )
        cx, cy = self.center_for_state(state)
        eye = self.canvas.create_oval(
            cx + 5,
            cy - 10,
            cx + 10,
            cy - 5,
            fill="#2d1f00",
            outline="",
        )
        self.pacman_ids.extend([pacman, eye])

    def draw_path(self, path):
        for item in self.path_overlay_ids:
            self.canvas.delete(item)
        self.path_overlay_ids.clear()

        if len(path) < 2:
            return

        points = []
        for state in path:
            points.extend(self.center_for_state(state))

        line = self.canvas.create_line(
            *points,
            fill="#ffd83a",
            width=3,
            dash=(4, 3),
            smooth=False,
        )
        self.path_overlay_ids.append(line)

        for index, state in enumerate(path[:-1], start=1):
            cx, cy = self.center_for_state(state)
            dot = self.canvas.create_oval(
                cx - 4,
                cy - 4,
                cx + 4,
                cy + 4,
                fill="#ffe87d",
                outline="",
            )
            self.path_overlay_ids.append(dot)
            if index < len(path) - 1:
                label = self.canvas.create_text(
                    cx,
                    cy - 14,
                    text=str(index),
                    fill="#fff8c7",
                    font=("Segoe UI", 8, "bold"),
                )
                self.path_overlay_ids.append(label)

    def draw_footer(self):
        footer_y = self.canvas_height - 28
        self.canvas.create_text(
            self.canvas_width / 2,
            footer_y,
            text=(
                "ESTADO DE LA TAREA: "
                f"PAC-MAN ({self.state_to_coord(self.start_state)})   |   "
                f"META VERDE ({self.state_to_coord(self.goal_state)})   |   "
                f"TRAMPA ROJA ({self.state_to_coord(self.trap_state)})"
            ),
            fill="#e9eef9",
            font=("Segoe UI", 11, "bold"),
        )

    def heading_from_states(self, previous_state, next_state):
        dx = next_state[0] - previous_state[0]
        dy = next_state[1] - previous_state[1]
        if dx > 0:
            return "right"
        if dx < 0:
            return "left"
        if dy > 0:
            return "up"
        return "down"

    def train_and_display(self):
        self.current_heading = "right"
        self.train_agent()

        reached_goal = self.best_path and self.best_path[-1] == self.goal_state
        route_text = " -> ".join(self.state_to_coord(state) for state in self.best_path)
        self.draw_scene()

        if self.status_var is not None:
            message = (
                "Entrenamiento completado. La ruta segura se obtuvo con Q-Learning."
                if reached_goal
                else "El entrenamiento termino, pero la ruta no alcanzo la meta. Ajusta episodios o muros."
            )
            self.status_var.set(
                message
                + " Supuesto aplicado: la disposicion de muros replica la imagen de forma aproximada."
            )

        if self.episode_var is not None:
            latest = self.training_history[-1] if self.training_history else (0, 0, 0)
            self.episode_var.set(
                f"Episodios: {self.episodes} | Ultimo registro: episodio {latest[0]}, recompensa {latest[1]}, epsilon {latest[2]}"
            )

        if self.route_var is not None:
            self.route_var.set(
                "Ruta final: " + (route_text if route_text else "no disponible")
            )

        print("\nPlan de desarrollo ejecutado:")
        print("1. Se definio el entorno GRID de 12x12 con coordenadas A-L y 1-12.")
        print("2. Se construyo una interfaz Tkinter en una sola clase.")
        print("3. Se implemento Q-Learning con recompensas para meta, trampa y muros.")
        print("4. Se extrajo y animo la mejor ruta aprendida.")

        print("\nResumen del entrenamiento:")
        for episode, reward, epsilon in self.training_history:
            print(
                f"- Episodio {episode:>4}: recompensa={reward:>4} | epsilon={epsilon}"
            )

        print("\nRuta final encontrada:")
        print(route_text if route_text else "No se pudo construir una ruta valida.")

        if self.root is not None and self.best_path:
            self.root.after(700, self.animate_best_path)

    def animate_best_path(self, index=0):
        if self.root is None or not self.best_path:
            return

        if index >= len(self.best_path):
            return

        if index > 0:
            self.current_heading = self.heading_from_states(
                self.best_path[index - 1], self.best_path[index]
            )

        self.draw_scene()
        self.draw_pacman(self.best_path[index], self.current_heading)
        self.root.after(260, lambda: self.animate_best_path(index + 1))

    def run(self):
        if self.root is not None:
            self.root.mainloop()


if __name__ == "__main__":
    app = PacmanQLearningApp(build_gui=True, auto_train=True)
    app.run()
