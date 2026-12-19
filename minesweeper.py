import tkinter as tk
import random
from tkinter import messagebox
import sys

def generateRandomBoard(rows, col, mine_count=None):
    total_cells = rows * col
    if mine_count is not None:
        if mine_count < 0 or mine_count > total_cells:
            raise ValueError(f"mine_count ({mine_count}) must be between 0 and {total_cells}")
        board = [["E" for _ in range(col)] for _ in range(rows)]
        for idx in random.sample(range(total_cells), mine_count):
            r, c = divmod(idx, col)
            board[r][c] = "M"
        return [board, mine_count]

    choices = ["E", "E", "E", "E", "E", "M"]
    mineCount = 0
    details = []
    board = [[] for _ in range(rows)]
    for i in range(rows):
        for _ in range(col):
            ranchar = random.choice(choices)
            if ranchar == "M":
                mineCount += 1
            board[i].append(ranchar)

    details.append(board)
    details.append(mineCount)
    return details


def numberMineBoard(board):
    vis = [["0" for _ in range(len(board[0]))] for _ in range(len(board))]
    numberOfRows = len(board)
    numberOfColumns = len(board[0])
    for i in range(0, numberOfRows):
        for j in range(0, numberOfColumns):
            if board[i][j] == "M":
                vis[i][j] = "M"
                for drow in range(-1, 2):
                    for dcol in range(-1, 2):
                        nrow = i + drow
                        ncol = j + dcol
                        if nrow >= 0 and nrow < numberOfRows and ncol >= 0 and ncol < numberOfColumns:
                            if board[nrow][ncol] == "M":
                                continue
                            tmp = int(vis[nrow][ncol]) + 1
                            vis[nrow][ncol] = str(tmp)

    return vis


def dfs(row, col, board, actualBoard, vis, buttons):
    vis[row][col] = 1
    board[row][col] = "B"
    buttons.add(len(board[0]) * row + col)
    for drow in range(-1, 2):
        for dcol in range(-1, 2):
            nrow = row + drow
            ncol = col + dcol
            if nrow >= 0 and nrow < len(board) and ncol >= 0 and ncol < len(board[0]) and not vis[nrow][ncol]:
                if actualBoard[nrow][ncol] == "0":
                    dfs(nrow, ncol, board, actualBoard, vis, buttons)
                else:
                    board[nrow][ncol] = actualBoard[nrow][ncol]
                    buttons.add(len(board[0]) * nrow + ncol)


def checkSpaces(mineCount, board, actualBoard, buttons):
    cnt = 0
    for i in range(len(board)):
        for j in range(len(board[0])):
            if board[i][j] == 'E':
                cnt += 1
    if cnt == mineCount:
        if buttons is not None:
            for i in range(len(board)):
                for j in range(len(board[0])):
                    val = i*len(board[0]) + j
                    if actualBoard[i][j] == 'M':
                        buttons[val].config(text="", bg="#76EEC6", state=tk.DISABLED, borderwidth=1,)
        return True
    return False


def markMinesAtEnd(board, actualBoard, buttons,disabledbuttons):
    if buttons is None:
        return
    for i in range(len(board)):
        for j in range(len(board[0])):
            val = i*len(board[0]) + j
            color = "red"
            if actualBoard[i][j] == 'M':
                if val in disabledbuttons:
                    color = "#E3CF57"
                    disabledbuttons.remove(val)
                label_text = actualBoard[i][j]  # Get the text from the label
                buttons[val].config(text=label_text,
                                                 bg=color, state=tk.DISABLED, borderwidth=1,)
    for i in disabledbuttons:
        buttons[i].config(text="X", bg="#C1CDCD", state=tk.DISABLED, borderwidth=1,)

def _neighbors(row, col, rows, cols, include_self=True):
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if not include_self and dr == 0 and dc == 0:
                continue
            nr, nc = row + dr, col + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                yield nr, nc


def _count_zero_component(numbered_board, start_row, start_col):
    if numbered_board[start_row][start_col] != "0":
        return 0
    rows = len(numbered_board)
    cols = len(numbered_board[0])
    visited = {(start_row, start_col)}
    stack = [(start_row, start_col)]
    while stack:
        r, c = stack.pop()
        for nr, nc in _neighbors(r, c, rows, cols, include_self=False):
            if (nr, nc) not in visited and numbered_board[nr][nc] == "0":
                visited.add((nr, nc))
                stack.append((nr, nc))
    return len(visited)


def _is_solvable_without_guessing(numbered_board, start_row, start_col, mine_count):
    """Return True if the board can be won from (start_row, start_col) using pure deduction."""
    if numbered_board[start_row][start_col] == "M":
        return False

    rows = len(numbered_board)
    cols = len(numbered_board[0])
    total_safe = rows * cols - mine_count
    revealed = set()
    flagged = set()
    active_clues = set()

    def reveal_from(sr, sc):
        stack = [(sr, sc)]
        while stack:
            r, c = stack.pop()
            if (r, c) in revealed or (r, c) in flagged:
                continue
            if numbered_board[r][c] == "M":
                return False
            revealed.add((r, c))
            if numbered_board[r][c] == "0":
                for nr, nc in _neighbors(r, c, rows, cols, include_self=False):
                    if (nr, nc) not in revealed and (nr, nc) not in flagged:
                        stack.append((nr, nc))
            else:
                active_clues.add((r, c))
        return True

    if not reveal_from(start_row, start_col):
        return False

    while len(revealed) < total_safe:
        progress = False
        constraints = {}

        for r, c in list(active_clues):
            k = int(numbered_board[r][c])
            unk = []
            f = 0
            for nr, nc in _neighbors(r, c, rows, cols, include_self=False):
                nb = (nr, nc)
                if nb in flagged:
                    f += 1
                elif nb not in revealed:
                    unk.append(nb)

            if not unk:
                active_clues.discard((r, c))
                continue

            rem = k - f
            if rem == 0:
                for cell in unk:
                    if not reveal_from(*cell):
                        return False
                active_clues.discard((r, c))
                progress = True
            elif rem == len(unk):
                flagged.update(unk)
                active_clues.discard((r, c))
                progress = True
            else:
                constraints[frozenset(unk)] = rem

        if progress:
            continue

        # Pairwise coupled-constraint deduction (subset and overlapping-region bounds).
        items = list(constraints.items())
        safe_found = set()
        mine_found = set()
        for i in range(len(items)):
            s1, m1 = items[i]
            for j in range(i + 1, len(items)):
                s2, m2 = items[j]
                shared = s1 & s2
                if not shared:
                    continue
                for a, ma, b, mb in ((s1, m1, s2, m2), (s2, m2, s1, m1)):
                    diff = b - a
                    if not diff:
                        continue
                    min_shared = max(0, ma - (len(a) - len(shared)))
                    max_shared = min(ma, len(shared))
                    if mb - min_shared == 0:
                        safe_found.update(diff)
                    elif mb - max_shared == len(diff):
                        mine_found.update(diff)

        if safe_found or mine_found:
            for cell in safe_found:
                if not reveal_from(*cell):
                    return False
            flagged.update(mine_found)
            continue

        # Global remaining-mine check.
        mines_left = mine_count - len(flagged)
        all_unk = [
            (r, c)
            for r in range(rows)
            for c in range(cols)
            if (r, c) not in revealed and (r, c) not in flagged
        ]
        if mines_left == 0:
            for cell in all_unk:
                if not reveal_from(*cell):
                    return False
            continue
        if mines_left == len(all_unk):
            flagged.update(all_unk)
            continue

        return False

    return True


def _apply_mine_layout(actualBoard, mine_positions):
    rows = len(actualBoard)
    cols = len(actualBoard[0])
    raw = [["E" for _ in range(cols)] for _ in range(rows)]
    for r, c in mine_positions:
        raw[r][c] = "M"
    numbered = numberMineBoard(raw)
    for r in range(rows):
        actualBoard[r][:] = numbered[r]


def _ensure_safe_first_move(crow, ccol, actualBoard, min_empty=5):
    rows = len(actualBoard)
    cols = len(actualBoard[0])
    total_cells = rows * cols
    mine_count = sum(1 for r in range(rows) for c in range(cols) if actualBoard[r][c] == "M")
    if mine_count >= total_cells:
        return
    if (
        _count_zero_component(actualBoard, crow, ccol) >= min_empty
        and _is_solvable_without_guessing(actualBoard, crow, ccol, mine_count)
    ):
        return

    all_cells = [(r, c) for r in range(rows) for c in range(cols)]

    # 1) Try random mine placement keeping the 3x3 around the first click mine-free.
    forbidden_3x3 = set(_neighbors(crow, ccol, rows, cols, include_self=True))
    candidates_3x3 = [cell for cell in all_cells if cell not in forbidden_3x3]
    if len(candidates_3x3) >= mine_count:
        for _ in range(250):
            picked = random.sample(candidates_3x3, mine_count)
            _apply_mine_layout(actualBoard, picked)
            if (
                _count_zero_component(actualBoard, crow, ccol) >= min_empty
                and _is_solvable_without_guessing(actualBoard, crow, ccol, mine_count)
            ):
                return

    # 2) Build a connected cluster of min_empty cells and keep its neighborhood mine-free.
    fallback_layout = None
    for _ in range(100):
        cluster = [(crow, ccol)]
        cluster_set = {(crow, ccol)}
        while len(cluster) < min_empty:
            frontier = [
                nb
                for r, c in cluster
                for nb in _neighbors(r, c, rows, cols, include_self=False)
                if nb not in cluster_set
            ]
            if not frontier:
                break
            nxt = random.choice(frontier)
            cluster.append(nxt)
            cluster_set.add(nxt)

        forbidden_cluster = {
            nb for r, c in cluster for nb in _neighbors(r, c, rows, cols, include_self=True)
        }
        candidates_cluster = [cell for cell in all_cells if cell not in forbidden_cluster]
        if len(candidates_cluster) < mine_count:
            break
        picked = random.sample(candidates_cluster, mine_count)
        if fallback_layout is None:
            fallback_layout = picked
        _apply_mine_layout(actualBoard, picked)
        if _is_solvable_without_guessing(actualBoard, crow, ccol, mine_count):
            return

    if fallback_layout is not None:
        _apply_mine_layout(actualBoard, fallback_layout)
        return

    # 3) Fallback for very dense custom boards: keep as large a safe zone around (crow, ccol) as fits.
    safe_zone = [(crow, ccol)]
    safe_set = {(crow, ccol)}
    idx = 0
    max_safe = total_cells - mine_count
    while len(safe_zone) < max_safe and idx < len(safe_zone):
        r, c = safe_zone[idx]
        idx += 1
        nbs = list(_neighbors(r, c, rows, cols, include_self=False))
        random.shuffle(nbs)
        for nb in nbs:
            if nb not in safe_set:
                safe_set.add(nb)
                safe_zone.append(nb)
                if len(safe_zone) >= max_safe:
                    break
    remaining = [cell for cell in all_cells if cell not in safe_set]
    _apply_mine_layout(actualBoard, remaining)


def playerClicks(crow, ccol, board, actualBoard, vis, mineCount, buttons, buttonsClear, disabledbuttons):
    if all(cell == "E" for row in board for cell in row):
        _ensure_safe_first_move(crow, ccol, actualBoard, min_empty=5)
    if actualBoard[crow][ccol] == "M":
        markMinesAtEnd(board, actualBoard, buttons,disabledbuttons)
        return "Lost"
    elif actualBoard[crow][ccol] != "0":
        board[crow][ccol] = actualBoard[crow][ccol]
    else:
        dfs(crow, ccol, board, actualBoard, vis, buttonsClear)
    if checkSpaces(mineCount, board, actualBoard, buttons):
        return "Win"

    return "Cont"


def create_board(board, actualBoard, coordinates, vis, buttonsclear, mineCount, dimensions):
    n = len(board)  # Number of rows
    m = len(board[0])  # Number of columns
    dimOfRow = dimensions[0][0]
    dimOfCol = dimensions[0][1]
    dimMines = dimensions[0][2] if len(dimensions[0]) > 2 else None
    disabledbuttons = []

    def close():
        print("Closing, Thanks for Playing!")
        root.destroy()
        sys.exit()
    
    def handle_left_click(value, buttons):
        # Handle left mouse button click (reveal logic)
        if value == -1:  # Check if the "New Board" button is pressed
            root.destroy()  # Close the current main window
            details = generateRandomBoard(dimOfRow, dimOfCol, dimMines)
            newboard = details[0]
            newmineCount = details[1]
            create_board(makeGameboard(newboard), numberMineBoard(newboard), makeCoordinates(
                newboard), makeVisited(newboard), buttonsclear, newmineCount, dimensions)  # Create a new board
        
        button = buttons[value]
        row = coordinates[value][0]
        col = coordinates[value][1]

        if value not in disabledbuttons:
            # Check if button 1 is clicked
            if playerClicks(row, col, board, actualBoard, vis, mineCount,  buttons, buttonsclear, disabledbuttons) == "Lost":
                # Display a pop-up dialog with "Yes" and "No" buttons
                response = messagebox.askyesno(
                    "Game Over", " You Lost\n Do you want to replay?", icon='warning')
                if response:  # If "Yes" is clicked
                    root.destroy()  # Close the current main window
                    details = generateRandomBoard(dimOfRow, dimOfCol, dimMines)
                    newboard = details[0]
                    newmineCount = details[1]
                    create_board(makeGameboard(newboard), numberMineBoard(newboard), makeCoordinates(
                        newboard), makeVisited(newboard), buttonsclear, newmineCount, dimensions)  # Create a new board
                else:
                    close()
            elif playerClicks(row, col, board, actualBoard, vis, mineCount,  buttons, buttonsclear,disabledbuttons) == 'Win':
                buttonlabel = actualBoard[row][col]
                button.config(text=buttonlabel, bg="lightblue",
                            state=tk.DISABLED, borderwidth=1,)
                response = messagebox.askyesno(
                    "You Won!", " You Cleared all the mines\n Do you want to replay?", icon='info')
                if response:  # If "Yes" is clicked
                    root.destroy()  # Close the current main window
                    details = generateRandomBoard(dimOfRow, dimCol, dimMines)
                    newboard = details[0]
                    newmineCount = details[1]
                    create_board(makeGameboard(newboard), numberMineBoard(newboard), makeCoordinates(
                        newboard), makeVisited(newboard), buttonsclear, newmineCount, dimensions)  # Create a new board
                else:
                    close()

            else:
                playerClicks(row, col, board, actualBoard, vis,
                            mineCount,  buttons, buttonsclear, disabledbuttons)
                buttonlabel = actualBoard[row][col]
                button.config(text=buttonlabel, bg="lightblue",
                            state=tk.DISABLED, borderwidth=1,)  # Disable the button
                for button_index in buttonsclear:
                    label_text = actualBoard[coordinates[button_index]
                                            [0]][coordinates[button_index][1]]
                    if label_text == "0":
                        label_text = " "
                    buttons[button_index].config(
                        text=label_text, bg="lightblue", state=tk.DISABLED, borderwidth=1,)
                buttonsclear.clear()

    def handle_right_click(value, buttons):
        # Handle right mouse button click (flag logic)
        button = buttons[value]
        row = coordinates[value][0]
        col = coordinates[value][1]
        if board[row][col] != "E":
            return
        buttonlabel = actualBoard[row][col]
        if value not in disabledbuttons:
            button.config(text='F', fg="red",  borderwidth=1,)
            disabledbuttons.append(value)
        else:
            button.config(text=" ", fg="red",  borderwidth=1,)
            disabledbuttons.remove(value)
    
    def closeExisting():
        root.destroy()
        backToMainMenu()

    # Create a new main window
    root = tk.Tk()
    root.title("Minesweeper")

    # Create a label widget
    label = tk.Label(root, text="")
    label.grid(row=0, column=0, columnspan=m)
    # Create multiple buttons with fixed size and unique values
    buttons = []
    colors = ["#F0FFFF", "#C1CDCD"]
    start = 0
    for i in range(n):
        for j in range(m):
            value = i * m + j
            cbg = colors[start]
            button = tk.Button(
            root,
            text=f" ",
            width=4,  # Adjust the width as needed
            height=2,  # Adjust the height as needed
            borderwidth=1,
            bg=cbg  # Adjust the background color as needed
            )
            button.bind("<Button-1>",lambda event, value=value: handle_left_click(value, buttons))
            button.bind("<Button-3>", lambda event, value=value: handle_right_click(value, buttons))
            buttons.append(button)
            button.grid(row=i+1, column=j, padx=0, pady=0)
            start = not start
        if m % 2 == 0:
            colors = colors[::-1]
    # Add a "New Board" button

    new_board_button = tk.Button(root, text="New Board")
    new_board_button.bind("<Button-1>",lambda event, value=value: handle_left_click(-1, buttons))
    new_board_button.grid(row=n+1, columnspan=m+1,  padx=10, pady=10)
    # Create the additional button
    additional_button = tk.Button(root, text="Main Menu", command= lambda: closeExisting())
    additional_button.grid(row=n+3, column=0, columnspan=m, padx=10, pady=5)

    root.protocol("WM_DELETE_WINDOW", close)
    # Start the Tkinter event loop
    root.mainloop()

# Create the initial board

def makeCoordinates(board):
    coordinates = {}
    for i in range(len(board)):
        for j in range(len(board[0])):
            coordinates[i*len(board[0]) + j] = (i, j)
    return coordinates


def makeVisited(board):
    vis = [[0 for _ in range(len(board[0]))] for _ in range(len(board))]
    return vis


def makeGameboard(board):
    gameboard = [['E' for _ in range(len(board[0]))]
                 for _ in range(len(board))]
    return gameboard

def backToMainMenu():
    dimensions = []
    def left_click(value):
        if value == 1:
            dimensions.append([9, 9, 10])
        elif value == 2:
            dimensions.append([14, 14, 30])
        elif value == 3:
            dimensions.append([18, 18, 60])
        root.destroy()
    
    def on_closing():
    # This function will be called when the window is closed
        root.destroy()
        sys.exit()

    # Create the main application window
    root = tk.Tk()
    root.title("Minesweeper")

    # Set window size
    window_width = 400
    window_height = 200
    root.geometry(f"{window_width}x{window_height}")

    # Place the window in the center of the screen
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    x = (screen_width - window_width) // 2
    y = (screen_height - window_height) // 2
    root.geometry(f"+{x}+{y}")

    # Create buttons for easy, medium, and hard
    button_frame = tk.Frame(root)
    button_frame.pack(pady=20)

    easy_button = tk.Button(button_frame, text="Easy",
                            padx=20, pady=10, command=lambda: left_click(1))
    medium_button = tk.Button(
        button_frame, text="Medium", padx=20, pady=10, command=lambda: left_click(2))
    hard_button = tk.Button(button_frame, text="Hard",
                            padx=20, pady=10, command=lambda: left_click(3))

    easy_button.grid(row=0, column=0, padx=10)
    medium_button.grid(row=0, column=1, padx=10)
    hard_button.grid(row=0, column=2, padx=10)

    # Create instruction label with "i" symbol (info)
    instruction_label = tk.Label(
        root, text="Instructions: \nLeft-click to choose difficulty \n\n i) Left-click to reveal \nii) Right-click to flag (F) \niii) Beaware of the Mines! (M)")
    instruction_label.pack()
    root.protocol("WM_DELETE_WINDOW", on_closing)
    # Start the Tkinter event loop
    root.mainloop()

    dimMines = dimensions[0][2] if len(dimensions[0]) > 2 else None
    details = generateRandomBoard(dimensions[0][0], dimensions[0][1], dimMines)
    board = details[0]
    mineCount = details[1]

    
    buttonsclear = set()
    create_board(makeGameboard(board), numberMineBoard(board), makeCoordinates(
        board), makeVisited(board), buttonsclear, mineCount, dimensions)


if __name__ == "__main__":
    backToMainMenu()