import pygame
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque

# === 1. 游戏与强化学习基础参数设置 ===
GRID_SIZE = 15      
CELL_SIZE = 40      
MARGIN = 60         
WINDOW_WIDTH = CELL_SIZE * (GRID_SIZE - 1) + MARGIN * 2 + 250 
WINDOW_HEIGHT = CELL_SIZE * (GRID_SIZE - 1) + MARGIN * 2

COLOR_BOARD = (230, 185, 122)  
COLOR_LINE = (0, 0, 0)         
COLOR_BLACK = (0, 0, 0)        
COLOR_WHITE = (255, 255, 255)  
COLOR_TEXT = (50, 50, 50)
COLOR_HIGHLIGHT = (0, 100, 200)

# 模式常量
MODE_AUTO = 0   
MODE_HUMAN = 1  

# RL 超参数 
LR = 0.001              
GAMMA = 0.99            
EPSILON = 1.0           
EPSILON_MIN = 0.0       
EPSILON_DECAY = 0.9995  
BATCH_SIZE = 32         
MEMORY_CAPACITY = 2000  

# === 2. 深度Q网络 (DQN) ===
class DQN(nn.Module):
    def __init__(self, input_size, output_size):
        super(DQN, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, output_size)
        )

    def forward(self, x):
        return self.fc(x)

# === 3. 游戏逻辑与环境 ===
def check_win(board, row, col, player):
    directions = [(1, 0), (0, 1), (1, 1), (1, -1)]
    for dr, dc in directions:
        count = 1
        r, c = row + dr, col + dc
        while 0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE and board[r][c] == player:
            count += 1
            r += dr
            c += dc
        r, c = row - dr, col - dc
        while 0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE and board[r][c] == player:
            count += 1
            r -= dr
            c -= dc
        if count >= 5:
            return True
    return False

def get_state_vector(board, current_player):
    state = np.zeros(GRID_SIZE * GRID_SIZE, dtype=np.float32)
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            idx = r * GRID_SIZE + c
            if board[r][c] == current_player: 
                state[idx] = 1.0  
            elif board[r][c] != 0: 
                state[idx] = -1.0 
    return state

# === 4. UI 绘制函数 ===
def draw_board(screen):
    screen.fill(COLOR_BOARD)
    for i in range(GRID_SIZE):
        start_y = end_y = MARGIN + i * CELL_SIZE
        pygame.draw.line(screen, COLOR_LINE, (MARGIN, start_y), (WINDOW_WIDTH - 250 - MARGIN, end_y), 2)
        start_x = end_x = MARGIN + i * CELL_SIZE
        pygame.draw.line(screen, COLOR_LINE, (start_x, MARGIN), (end_x, WINDOW_HEIGHT - MARGIN), 2)

def draw_pieces(screen, board):
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            if board[row][col] != 0:
                pos_x = MARGIN + col * CELL_SIZE
                pos_y = MARGIN + row * CELL_SIZE
                color = COLOR_BLACK if board[row][col] == 1 else COLOR_WHITE
                pygame.draw.circle(screen, color, (pos_x, pos_y), CELL_SIZE // 2 - 4)

def draw_main_ui(screen, font, action_info, last_reward, episode_reward, epsilon_info, episode_info, game_over, winner, game_mode, history_btn_rect):
    x_offset = WINDOW_WIDTH - 230
    y_offset = MARGIN
    
    mode_text = "MODE: AI vs AI" if game_mode == MODE_AUTO else "MODE: AI vs HUMAN"
    white_text = "White: AI 2 (DQN)" if game_mode == MODE_AUTO else "White: Human (You)"
    
    status_text = "Playing" if not game_over else f"{winner} Wins!"
    status_color = (0, 128, 0) if not game_over else (255, 0, 0)

    texts = [
        (mode_text, COLOR_HIGHLIGHT),
        ("[SPACE] to toggle", (100, 100, 100)),
        ("[R] to reset Epsilon", (100, 100, 100)),
        ("-------------------", COLOR_TEXT),
        ("Status: " + status_text, status_color),
        (f"Episode: {episode_info}", COLOR_TEXT),
        (f"AI Epsilon: {epsilon_info:.3f}", COLOR_TEXT),
        (f"Last Action: {action_info}", COLOR_TEXT),
        # 新增单步奖励显示，和累积奖励分开
        (f"Step Reward: {last_reward:.1f}", COLOR_TEXT),
        (f"Total Reward: {episode_reward:.1f}", (200, 50, 50)), 
        ("-------------------", COLOR_TEXT),
        ("Black: AI 1 (DQN)", COLOR_TEXT),
        (white_text, COLOR_TEXT)
    ]
    
    for i, (text, color) in enumerate(texts):
        render_font = pygame.font.SysFont("arial", 16) if "[" in text else font
        surface = render_font.render(text, True, color)
        screen.blit(surface, (x_offset, y_offset + i * 30))

    # 绘制打开历史记录的按钮
    pygame.draw.rect(screen, (70, 130, 180), history_btn_rect, border_radius=5)
    btn_surface = font.render("Open Full History", True, (255, 255, 255))
    btn_rect_center = btn_surface.get_rect(center=history_btn_rect.center)
    screen.blit(btn_surface, btn_rect_center)

def draw_history_screen(screen, font, reward_history, scroll_y, back_btn_rect):
    """绘制单独的历史记录界面"""
    screen.fill((245, 245, 245)) # 浅灰色背景，区分游戏主界面
    
    # 绘制返回按钮
    pygame.draw.rect(screen, (200, 80, 80), back_btn_rect, border_radius=5)
    back_surf = font.render("< Back to Game", True, (255, 255, 255))
    screen.blit(back_surf, back_surf.get_rect(center=back_btn_rect.center))
    
    # 标题
    title_font = pygame.font.SysFont("arial", 28, bold=True)
    title_surf = title_font.render("Full Reward History", True, COLOR_TEXT)
    screen.blit(title_surf, (WINDOW_WIDTH // 2 - title_surf.get_width() // 2, 30))
    
    # 表头
    header_font = pygame.font.SysFont("arial", 20, bold=True)
    h_ep = header_font.render("Episode", True, COLOR_TEXT)
    h_rw = header_font.render("Total Reward", True, COLOR_TEXT)
    h_wn = header_font.render("Winner", True, COLOR_TEXT)
    
    start_x = WINDOW_WIDTH // 2 - 200
    screen.blit(h_ep, (start_x, 80))
    screen.blit(h_rw, (start_x + 120, 80))
    screen.blit(h_wn, (start_x + 280, 80))
    pygame.draw.line(screen, COLOR_TEXT, (start_x, 110), (start_x + 400, 110), 2)
    
    # 绘制列表项 (带滚动条支持)
    y_pos = 120 + scroll_y
    for ep, total_reward, winner in reward_history:
        # 只渲染在屏幕可见范围内的文字，优化性能
        if 80 < y_pos < WINDOW_HEIGHT:
            rw_color = (0, 150, 0) if total_reward > 0 else (200, 0, 0)
            ep_surf = font.render(str(ep), True, COLOR_TEXT)
            rw_surf = font.render(f"{total_reward:.1f}", True, rw_color)
            wn_surf = font.render(winner, True, COLOR_TEXT)
            
            screen.blit(ep_surf, (start_x, y_pos))
            screen.blit(rw_surf, (start_x + 120, y_pos))
            screen.blit(wn_surf, (start_x + 280, y_pos))
            pygame.draw.line(screen, (200, 200, 200), (start_x, y_pos + 25), (start_x + 400, y_pos + 25), 1)
        y_pos += 35

# === 5. 主循环与训练逻辑 ===
def main():
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Q-Learning 五子棋 (带独立历史界面)")
    font = pygame.font.SysFont("arial", 20) 
    clock = pygame.time.Clock()

    state_size = GRID_SIZE * GRID_SIZE
    action_size = GRID_SIZE * GRID_SIZE
    model = DQN(state_size, action_size)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    memory = deque(maxlen=MEMORY_CAPACITY)

    global EPSILON

    episode = 1
    board = [[0 for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]
    current_player = 1 
    game_mode = MODE_AUTO 
    
    last_action_str = "None"
    last_step_reward = 0.0 # 单步奖励
    episode_reward = 0.0   # 本局累积奖励
    winner_str = ""

    # === 界面与历史记录控制变量 ===
    reward_history = [] 
    show_history_screen = False 
    history_scroll_y = 0 
    
    history_btn_rect = pygame.Rect(WINDOW_WIDTH - 230, 440, 200, 35)
    back_btn_rect = pygame.Rect(20, 20, 150, 40)

    running = True
    game_over = False

    while running:
        
        # ==========================================
        # 画面渲染层：根据状态决定画游戏还是画历史界面
        # ==========================================
        if show_history_screen:
            draw_history_screen(screen, font, reward_history, history_scroll_y, back_btn_rect)
            pygame.display.flip()
            clock.tick(30)
            
            # 历史界面的事件监听
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1 and back_btn_rect.collidepoint(event.pos):
                        show_history_screen = False # 点击返回按钮
                    elif event.button == 4: # 滚轮向上
                        history_scroll_y += 30
                    elif event.button == 5: # 滚轮向下
                        # 防止无限往下滚
                        max_scroll = max(0, len(reward_history) * 35 - (WINDOW_HEIGHT - 150))
                        if history_scroll_y > -max_scroll:
                            history_scroll_y -= 30
            continue # 如果在历史界面，跳过下方的游戏逻辑，保持游戏暂停

        # 如果不在历史界面，渲染游戏主界面
        draw_board(screen)
        draw_pieces(screen, board)
        draw_main_ui(screen, font, last_action_str, last_step_reward, episode_reward, EPSILON, episode, game_over, winner_str, game_mode, history_btn_rect)
        pygame.display.flip()

        if game_mode == MODE_AUTO:
            clock.tick(30)
        else:
            clock.tick(15)

        # ==========================================
        # 游戏事件监听层
        # ==========================================
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    game_mode = MODE_HUMAN if game_mode == MODE_AUTO else MODE_AUTO
                elif event.key == pygame.K_r:
                    EPSILON = 1.0
            
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1: 
                    mouse_pos = event.pos
                    
                    # 检查是否点击了打开历史记录按钮
                    if history_btn_rect.collidepoint(mouse_pos):
                        show_history_screen = True
                    
                    # 人类回合落子
                    elif current_player == 2 and game_mode == MODE_HUMAN and not game_over:
                        col = round((mouse_pos[0] - MARGIN) / CELL_SIZE)
                        row = round((mouse_pos[1] - MARGIN) / CELL_SIZE)

                        if 0 <= col < GRID_SIZE and 0 <= row < GRID_SIZE and board[row][col] == 0:
                            board[row][col] = 2 
                            last_step_reward = -0.1 # 人类走一步没有明显惩罚
                            if check_win(board, row, col, 2):
                                last_step_reward = -10.0 # 人类赢了，单步大惩罚
                                episode_reward += last_step_reward # 扣除累积奖励
                                winner_str = "Human"
                                game_over = True
                            if not game_over:
                                current_player = 1 

        # ==========================================
        # 游戏状态控制层
        # ==========================================
        if game_over:
            pygame.time.delay(1000) 
            
            # 【重点】将这一局的所有信息打包存入永久历史列表
            reward_history.append((episode, episode_reward, winner_str))
            
            # 自动滚动到最底部，确保一打开历史记录就能看到最新的一局
            max_scroll = max(0, len(reward_history) * 35 - (WINDOW_HEIGHT - 150))
            history_scroll_y = -max_scroll

            # 重置环境
            board = [[0 for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]
            current_player = 1
            game_over = False
            episode += 1
            last_action_str = "Reset"
            last_step_reward = 0.0
            episode_reward = 0.0 
            winner_str = ""
            continue

        # ==========================================
        # AI 核心逻辑层
        # ==========================================
        is_ai_turn = (current_player == 1) or (current_player == 2 and game_mode == MODE_AUTO)

        if is_ai_turn and not game_over:
            if game_mode == MODE_HUMAN:
                pygame.time.delay(300) 

            state = get_state_vector(board, current_player)
            available_actions = [r * GRID_SIZE + c for r in range(GRID_SIZE) for c in range(GRID_SIZE) if board[r][c] == 0]
            
            if not available_actions:
                game_over = True
                winner_str = "Draw"
                continue

            if random.random() < EPSILON:
                action = random.choice(available_actions)
            else:
                with torch.no_grad():
                    state_tensor = torch.FloatTensor(state)
                    q_values = model(state_tensor).numpy()
                    valid_q_values = {a: q_values[a] for a in available_actions}
                    action = max(valid_q_values, key=valid_q_values.get)

            row, col = action // GRID_SIZE, action % GRID_SIZE
            last_action_str = f"({'Black' if current_player==1 else 'White'} {row}, {col})"
            
            board[row][col] = current_player 
            
            reward = 0.1 
            done = False
            
            if check_win(board, row, col, current_player):
                reward = 10.0 
                done = True
                winner_str = "AI 1 (Black)" if current_player == 1 else "AI 2 (White)"
                game_over = True
            
            # 更新 UI 面板显示的数据
            last_step_reward = reward
            episode_reward += reward 
            
            next_state = get_state_vector(board, current_player)
            memory.append((state, action, reward, next_state, done))

            # 训练网络
            if len(memory) > BATCH_SIZE:
                batch = random.sample(memory, BATCH_SIZE)
                b_states, b_actions, b_rewards, b_next_states, b_dones = zip(*batch)
                
                b_states = torch.FloatTensor(np.array(b_states))
                b_actions = torch.LongTensor(b_actions).unsqueeze(1)
                b_rewards = torch.FloatTensor(b_rewards).unsqueeze(1)
                b_next_states = torch.FloatTensor(np.array(b_next_states))
                b_dones = torch.FloatTensor(b_dones).unsqueeze(1)

                curr_q = model(b_states).gather(1, b_actions)
                with torch.no_grad():
                    next_q = model(b_next_states).max(1)[0].unsqueeze(1)
                    target_q = b_rewards + GAMMA * next_q * (1 - b_dones)

                loss = loss_fn(curr_q, target_q)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            if EPSILON > EPSILON_MIN:
                EPSILON *= EPSILON_DECAY

            if not game_over:
                current_player = 3 - current_player 

    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()