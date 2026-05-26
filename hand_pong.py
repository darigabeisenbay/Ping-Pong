"""
Hand Pong — управление ракеткой жестами руки
Используется: MediaPipe Hands (Google) + OpenCV + Pygame
"""

import cv2
import pygame
import numpy as np
import sys

# Новый API mediapipe 0.10.x
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import HandLandmarkerOptions, HandLandmarker
from mediapipe import Image, ImageFormat
import mediapipe as mp

# ─────────────────────────────────────────
#  НАСТРОЙКИ
# ─────────────────────────────────────────
WIN_W, WIN_H   = 900, 600
CAM_W, CAM_H   = 320, 240
PADDLE_W       = 14
PADDLE_H       = 90
BALL_SIZE      = 14
FPS            = 60

C_BG           = (10,  12,  20)
C_GRID         = (20,  25,  40)
C_PADDLE       = (80, 200, 255)
C_PADDLE_GLOW  = (30,  90, 140)
C_WALL         = (60,  70, 100)
C_BALL         = (255, 220,  60)
C_BALL_TRAIL   = (180, 100,  20)
C_TEXT         = (200, 210, 230)
C_ACCENT       = (80, 200, 255)
C_SCORE        = (255, 220,  60)
C_HAND_DOT     = (100, 255, 150)

WALL_X         = WIN_W - 40

# ─────────────────────────────────────────
#  ИНИЦИАЛИЗАЦИЯ pygame
# ─────────────────────────────────────────
pygame.init()
screen = pygame.display.set_mode((WIN_W, WIN_H))
pygame.display.set_caption("Hand Pong — управляй рукой!")
clock = pygame.time.Clock()

font_big   = pygame.font.SysFont("monospace", 64, bold=True)
font_mid   = pygame.font.SysFont("monospace", 28, bold=True)
font_small = pygame.font.SysFont("monospace", 18)

# ─────────────────────────────────────────
#  MEDIAPIPE — новый Tasks API
# ─────────────────────────────────────────
import urllib.request, os

MODEL_PATH = "hand_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("Скачиваю модель MediaPipe (~9 MB)...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
    urllib.request.urlretrieve(url, MODEL_PATH)
    print("Модель скачана!")

options = HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
detector = HandLandmarker.create_from_options(options)

# Камера
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("Камера не найдена!")
    sys.exit(1)

# ─────────────────────────────────────────
#  СОСТОЯНИЕ ИГРЫ
# ─────────────────────────────────────────
def reset_ball(speed=5.0):
    import random
    angle = random.uniform(-0.6, 0.6)
    vx = -speed
    vy = speed * angle
    return [WIN_W // 2, WIN_H // 2, vx, vy]

state = {
    "paddle_y"    : WIN_H // 2 - PADDLE_H // 2,
    "hand_y"      : 0.5,
    "hand_visible": False,
    "ball"        : reset_ball(),
    "score"       : 0,
    "best"        : 0,
    "lives"       : 3,
    "hits"        : 0,
    "trail"       : [],
    "game_over"   : False,
    "paused"      : False,
    "speed"       : 5.0,
    "cam_frame"   : None,
    "hand_pts"    : [],
}

# ─────────────────────────────────────────
#  ОТРИСОВКА
# ─────────────────────────────────────────
def draw_grid():
    for x in range(0, WIN_W, 50):
        pygame.draw.line(screen, C_GRID, (x, 0), (x, WIN_H))
    for y in range(0, WIN_H, 50):
        pygame.draw.line(screen, C_GRID, (0, y), (WIN_W, y))

def draw_wall():
    pygame.draw.rect(screen, C_WALL, (WALL_X, 0, WIN_W - WALL_X, WIN_H))
    pygame.draw.line(screen, C_ACCENT, (WALL_X, 0), (WALL_X, WIN_H), 2)

def draw_paddle(y):
    px = 30
    pygame.draw.rect(screen, C_PADDLE_GLOW,
                     pygame.Rect(px - 6, y - 6, PADDLE_W + 12, PADDLE_H + 12),
                     border_radius=10)
    pygame.draw.rect(screen, C_PADDLE,
                     pygame.Rect(px, y, PADDLE_W, PADDLE_H),
                     border_radius=8)
    pygame.draw.rect(screen, (180, 240, 255),
                     pygame.Rect(px + 3, y + 6, 4, PADDLE_H - 12),
                     border_radius=4)

def draw_ball(bx, by, trail):
    for i, (tx, ty) in enumerate(trail):
        r = max(2, BALL_SIZE // 2 - (len(trail) - i) // 2)
        color = (
            int(C_BALL_TRAIL[0] * i / max(len(trail), 1)),
            int(C_BALL_TRAIL[1] * i / max(len(trail), 1)),
            20,
        )
        pygame.draw.circle(screen, color, (int(tx), int(ty)), r)
    pygame.draw.circle(screen, C_BALL, (int(bx), int(by)), BALL_SIZE)
    pygame.draw.circle(screen, (255, 255, 200), (int(bx) - 4, int(by) - 4), 4)

def draw_hud(score, best, lives, speed, hand_visible):
    s = font_big.render(str(score), True, C_SCORE)
    screen.blit(s, (WIN_W // 2 - s.get_width() // 2, 10))
    b = font_small.render(f"best: {best}", True, C_TEXT)
    screen.blit(b, (WIN_W // 2 - b.get_width() // 2, 78))
    for i in range(lives):
        pygame.draw.circle(screen, C_BALL, (WIN_W - 30 - i * 28, 24), 9)
    sp = font_small.render(f"speed x{speed:.1f}", True, C_TEXT)
    screen.blit(sp, (10, 10))
    dot_col = C_HAND_DOT if hand_visible else (100, 50, 50)
    label = "ruka naydena" if hand_visible else "pokaji ruku v kameru"
    lbl = font_small.render(label, True, dot_col)
    screen.blit(lbl, (10, WIN_H - 30))

def draw_cam_preview(frame, hand_pts):
    if frame is None:
        return
    small = cv2.resize(frame, (CAM_W, CAM_H))
    small = cv2.flip(small, 1)
    if hand_pts:
        h_px, w_px = small.shape[:2]
        for pt in hand_pts:
            cx = int(pt[0] * w_px)
            cy = int(pt[1] * h_px)
            cv2.circle(small, (cx, cy), 4, (100, 255, 150), -1)
    small_rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    surf = pygame.surfarray.make_surface(np.transpose(small_rgb, (1, 0, 2)))
    cam_x, cam_y = 10, WIN_H - CAM_H - 45
    pygame.draw.rect(screen, C_WALL,
                     pygame.Rect(cam_x - 2, cam_y - 2, CAM_W + 4, CAM_H + 4),
                     border_radius=6)
    screen.blit(surf, (cam_x, cam_y))

def draw_game_over(score, best):
    overlay = pygame.Surface((WIN_W, WIN_H), pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 160))
    screen.blit(overlay, (0, 0))
    go  = font_big.render("GAME OVER", True, (255, 80, 80))
    sc  = font_mid.render(f"Score: {score}   Best: {best}", True, C_TEXT)
    rst = font_mid.render("Press R to restart", True, C_ACCENT)
    screen.blit(go,  (WIN_W // 2 - go.get_width()  // 2, 180))
    screen.blit(sc,  (WIN_W // 2 - sc.get_width()  // 2, 280))
    screen.blit(rst, (WIN_W // 2 - rst.get_width() // 2, 350))

def draw_pause():
    overlay = pygame.Surface((WIN_W, WIN_H), pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 120))
    screen.blit(overlay, (0, 0))
    p = font_big.render("PAUSE", True, C_ACCENT)
    screen.blit(p, (WIN_W // 2 - p.get_width() // 2, WIN_H // 2 - 40))

# ─────────────────────────────────────────
#  ИГРОВОЙ ЦИКЛ
# ─────────────────────────────────────────
print("Hand Pong запущен!")
print("P - pause  R - restart  ESC - exit")

running = True
while running:

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False
            elif event.key == pygame.K_p:
                state["paused"] = not state["paused"]
            elif event.key == pygame.K_r:
                state.update({
                    "score": 0, "lives": 3, "hits": 0,
                    "speed": 5.0, "game_over": False,
                    "ball": reset_ball(5.0), "trail": [], "paused": False,
                })

    # Захват кадра
    ret, frame = cap.read()
    if ret:
        state["cam_frame"] = frame.copy()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = Image(image_format=ImageFormat.SRGB, data=rgb)
        result = detector.detect(mp_image)

        if result.hand_landmarks:
            lm = result.hand_landmarks[0]
            # WRIST=0, MIDDLE_FINGER_MCP=9
            wrist_y  = lm[0].y
            middle_y = lm[9].y
            hand_y_norm = (wrist_y + middle_y) / 2.0
            state["hand_y"] = state["hand_y"] * 0.6 + hand_y_norm * 0.4
            state["hand_visible"] = True
            state["hand_pts"] = [(lm[i].x, lm[i].y) for i in range(21)]
        else:
            state["hand_visible"] = False
            state["hand_pts"] = []

    # Позиция ракетки
    target_y = state["hand_y"] * WIN_H - PADDLE_H // 2
    target_y = max(0, min(WIN_H - PADDLE_H, target_y))
    state["paddle_y"] += (target_y - state["paddle_y"]) * 0.25

    # Физика мяча
    if not state["paused"] and not state["game_over"]:
        bx, by, vx, vy = state["ball"]
        bx += vx
        by += vy

        state["trail"].append((bx, by))
        if len(state["trail"]) > 18:
            state["trail"].pop(0)

        if by - BALL_SIZE <= 0:
            by = BALL_SIZE; vy = abs(vy)
        elif by + BALL_SIZE >= WIN_H:
            by = WIN_H - BALL_SIZE; vy = -abs(vy)

        if bx + BALL_SIZE >= WALL_X:
            bx = WALL_X - BALL_SIZE; vx = -abs(vx)
            state["score"] += 1; state["hits"] += 1
            if state["score"] > state["best"]:
                state["best"] = state["score"]
            if state["hits"] % 3 == 0:
                state["speed"] = min(state["speed"] + 0.7, 16.0)
                spd = state["speed"]
                mag = (vx**2 + vy**2) ** 0.5
                vx = -spd * abs(vx) / mag
                vy = spd * vy / mag

        paddle_rect = pygame.Rect(30, int(state["paddle_y"]), PADDLE_W, PADDLE_H)
        ball_rect   = pygame.Rect(int(bx) - BALL_SIZE, int(by) - BALL_SIZE,
                                  BALL_SIZE * 2, BALL_SIZE * 2)

        if ball_rect.colliderect(paddle_rect) and vx < 0:
            rel = (by - (state["paddle_y"] + PADDLE_H / 2)) / (PADDLE_H / 2)
            rel = max(-1.0, min(1.0, rel))
            spd = (vx**2 + vy**2) ** 0.5
            vx = abs(vx) * 1.05
            vy = rel * spd * 0.9
            bx = 30 + PADDLE_W + BALL_SIZE + 1
        elif bx - BALL_SIZE < 0:
            state["lives"] -= 1
            state["trail"] = []
            if state["lives"] <= 0:
                state["game_over"] = True
            else:
                state["ball"] = reset_ball(state["speed"])
                state["speed"] = max(5.0, state["speed"] - 0.5)
                continue

        state["ball"] = [bx, by, vx, vy]

    # Рендер
    screen.fill(C_BG)
    draw_grid()
    draw_wall()
    draw_paddle(int(state["paddle_y"]))
    draw_ball(*state["ball"][:2], state["trail"])
    draw_hud(state["score"], state["best"], state["lives"],
             state["speed"], state["hand_visible"])
    draw_cam_preview(state["cam_frame"], state["hand_pts"])

    if state["paused"]:
        draw_pause()
    if state["game_over"]:

        draw_game_over(state["score"], state["best"])

    pygame.display.flip()
    clock.tick(FPS)

cap.release()
detector.close()
pygame.quit()
print("Игра закрыта. Рекорд:", state["best"])