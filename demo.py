# Interactive evolutionary gallery (3x3 or 4x4 grid on the RIGHT)
# - Click images to toggle selection (green border = score 1)
# - Click EVOLVE (or press 'E') to run one CMA-ES step using selected=1, others=0
# - Set GRID = 3 or 4 to choose 3x3 or 4x4

import pygame
import numpy as np
import torch
from circuit_toolkit.Optimizers import CholeskyCMAES
from circuit_toolkit.GAN_utils import upconvGAN

# ------------------------ Config ------------------------
GRID = 4  # <-- change to 3 for 3x3
LATENT_DIM = 4096
SCREEN_W, SCREEN_H = 1280, 720

# Right panel layout (grid area)
RIGHT_MARGIN = 20
TOP_MARGIN = 20
BOTTOM_MARGIN = 20
GRID_GAP = 8  # gap between tiles
LEFT_UI_W = 360  # left control panel width

# Compute tile size to fit vertically and horizontally within the right panel
GRID_AREA_W = SCREEN_W - LEFT_UI_W - RIGHT_MARGIN - 20  # 20 extra padding before right margin
GRID_AREA_H = SCREEN_H - TOP_MARGIN - BOTTOM_MARGIN
tile_w = (GRID_AREA_W - (GRID - 1) * GRID_GAP) // GRID
tile_h = (GRID_AREA_H - (GRID - 1) * GRID_GAP) // GRID
TILE = int(min(tile_w, tile_h))
GRID_W = GRID * TILE + (GRID - 1) * GRID_GAP
GRID_H = GRID * TILE + (GRID - 1) * GRID_GAP
GRID_X = SCREEN_W - RIGHT_MARGIN - GRID_W
GRID_Y = (SCREEN_H - GRID_H) // 2  # vertical centering

POP_SIZE = GRID * GRID  # number of images per generation

# ------------------------ PyGame Setup ------------------------
pygame.init()
screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
clock = pygame.time.Clock()
font = pygame.font.Font(None, 30)
running = True

# ------------------------ Torch Device ------------------------
device = (
    torch.device("cuda")
    if torch.cuda.is_available()
    else torch.device("mps")
    if torch.backends.mps.is_available()
    else torch.device("cpu")
)

# ------------------------ Model & Optimizer ------------------------
G = upconvGAN("fc6").to(device).eval()
G.requires_grad_(False)

# Initialize a population of latent codes
init_codes = np.random.randn(1, LATENT_DIM).astype(np.float32)
optimizer = CholeskyCMAES(
    space_dimen=LATENT_DIM,
    population_size=POP_SIZE,
    init_code=init_codes.copy(),  # CMA-ES internal state uses the batch as initial population
    init_sigma=2.0,
)
current_codes = np.random.randn(POP_SIZE, LATENT_DIM).astype(np.float32)


# ------------------------ State ------------------------
current_images = []         # list[pygame.Surface]
image_rects = []            # list[pygame.Rect]
clicked_scores = [0.0] * POP_SIZE

# UI elements (left panel)
EVOLVE_BTN = pygame.Rect(40, 250, LEFT_UI_W - 80, 60)
RESET_BTN = pygame.Rect(40, 330, LEFT_UI_W - 80, 40)
HELP_BOX = pygame.Rect(30, 30, LEFT_UI_W - 40, 180)

# ------------------------ Helpers ------------------------
def layout_grid_rects():
    rects = []
    for idx in range(POP_SIZE):
        r = idx // GRID
        c = idx % GRID
        x = GRID_X + c * (TILE + GRID_GAP)
        y = GRID_Y + r * (TILE + GRID_GAP)
        rects.append(pygame.Rect(x, y, TILE, TILE))
    return rects

def tensor_to_surface(img_tensor: torch.Tensor) -> pygame.Surface:
    """
    img_tensor: (3, H, W) in [-1, 1] (as returned by upconvGAN.visualize)
    returns pygame.Surface scaled to TILE×TILE
    """
    img_np = img_tensor.permute(1, 2, 0).cpu().numpy()
    # img_np = ((img_np + 1.0) * 127.5).clip(0, 255).astype(np.uint8)  # to [0, 255]
    img_np = (img_np * 255).clip(0, 255).astype(np.uint8)  # to [0, 255]
    surf = pygame.surfarray.make_surface(img_np.swapaxes(0, 1))
    surf = pygame.transform.smoothscale(surf, (TILE, TILE))
    return surf

def generate_images():
    global current_images, image_rects
    with torch.no_grad():
        lat = torch.from_numpy(current_codes).float().to(device)  # (POP, 4096)
        imgs = G.visualize(lat)  # (POP, 3, H, W)
    current_images = [tensor_to_surface(imgs[i]) for i in range(POP_SIZE)]
    image_rects = layout_grid_rects()

def evolve_once():
    global current_codes, clicked_scores
    scores = np.array(clicked_scores, dtype=np.float32)
    # If none selected, do nothing (or small nudge)
    if scores.sum() == 0:
        return
    current_codes = optimizer.step_simple(scores, current_codes)
    # Reset clicks for next round
    clicked_scores = [0.0] * POP_SIZE
    generate_images()

def reset_latents():
    global current_codes, clicked_scores, optimizer
    init_codes = np.random.randn(1, LATENT_DIM).astype(np.float32)
    optimizer = CholeskyCMAES(
        space_dimen=LATENT_DIM,
        population_size=POP_SIZE,
        init_code=init_codes.copy(),  # CMA-ES internal state uses the batch as initial population
        init_sigma=2.0,
    )
    current_codes = np.random.randn(POP_SIZE, LATENT_DIM).astype(np.float32)
    clicked_scores = [0.0] * POP_SIZE
    generate_images()

# ------------------------ Initial render ------------------------
generate_images()

# ------------------------ Main Loop ------------------------
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_e:  # quick evolve
                evolve_once()
            elif event.key == pygame.K_r:  # quick reset
                reset_latents()

        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            mx, my = event.pos

            # Buttons
            if EVOLVE_BTN.collidepoint(mx, my):
                evolve_once()
                continue
            if RESET_BTN.collidepoint(mx, my):
                reset_latents()
                continue

            # Grid selection (toggle)
            for i, rect in enumerate(image_rects):
                if rect.collidepoint(mx, my):
                    clicked_scores[i] = 0.0 if clicked_scores[i] > 0 else 1.0
                    break

    # -------- Draw --------
    screen.fill((10, 10, 10))
    # Left panel BG
    pygame.draw.rect(screen, (24, 24, 32), (0, 0, LEFT_UI_W, SCREEN_H))
    # Help box
    pygame.draw.rect(screen, (18, 18, 26), HELP_BOX, border_radius=10)
    pygame.draw.rect(screen, (70, 70, 90), HELP_BOX, 2, border_radius=10)
    lines = [
        f"Generative Gallery ({GRID}×{GRID})",
        "• Click tiles to toggle selection",
        "• Selected = score 1 (green)",
        "• Others = 0",
        "• Press E or click EVOLVE",
        "• Press R to reset",
    ]
    ty = HELP_BOX.y + 14
    for ln in lines:
        surf = font.render(ln, True, (220, 220, 230))
        screen.blit(surf, (HELP_BOX.x + 12, ty))
        ty += 28

    # Buttons
    pygame.draw.rect(screen, (44, 88, 200), EVOLVE_BTN, border_radius=10)
    pygame.draw.rect(screen, (230, 230, 240), EVOLVE_BTN, 2, border_radius=10)
    txt = font.render("EVOLVE  (E)", True, (255, 255, 255))
    screen.blit(txt, txt.get_rect(center=EVOLVE_BTN.center))

    pygame.draw.rect(screen, (90, 30, 30), RESET_BTN, border_radius=8)
    pygame.draw.rect(screen, (230, 230, 240), RESET_BTN, 2, border_radius=8)
    txt2 = font.render("Reset Latents  (R)", True, (255, 255, 255))
    screen.blit(txt2, txt2.get_rect(center=RESET_BTN.center))

    # Selection count
    sel_ct = int(sum(clicked_scores))
    sel_text = font.render(f"Selected: {sel_ct}/{POP_SIZE}", True, (230, 230, 240))
    screen.blit(sel_text, (40, 400))

    # Grid frame
    pygame.draw.rect(
        screen, (60, 60, 70), (GRID_X - 10, GRID_Y - 10, GRID_W + 20, GRID_H + 20), 2, border_radius=12
    )

    # Draw images and borders
    for i, (surf_img, rect) in enumerate(zip(current_images, image_rects)):
        screen.blit(surf_img, rect)
        if clicked_scores[i] > 0:
            pygame.draw.rect(screen, (0, 200, 0), rect, 3, border_radius=6)
        else:
            pygame.draw.rect(screen, (200, 200, 210), rect, 1, border_radius=6)

    pygame.display.flip()
    clock.tick(60)

pygame.quit()