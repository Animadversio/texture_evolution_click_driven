# Interactive evolutionary gallery with left-panel means (no overlap)
# - Left panel: Help (top), Current/Previous CMA-ES means (middle), Buttons (bottom)
# - Right panel: 3x3 or 4x4 gallery; click to toggle selection (1/0)
# - Press E or click EVOLVE to advance CMA-ES using selected=1, others=0
# - Press R or click Reset to restart
# - Set GRID = 3 or 4 to choose 3x3 or 4x4

import pygame
import numpy as np
import torch
from circuit_toolkit.Optimizers import CholeskyCMAES
from circuit_toolkit.GAN_utils import upconvGAN

EVOL_SIGMA = 3.0 # spread of the population. 
# ------------------------ Config ------------------------
GRID = 4            # <-- change to 3 for 3x3
LATENT_DIM = 4096
SCREEN_W, SCREEN_H = 1280, 720

# Layout constants
LEFT_UI_W = 360
RIGHT_MARGIN = 20
TOP_MARGIN = 20
BOTTOM_MARGIN = 20
GRID_GAP = 8

# Left panel sections
LEFT_PAD = 30
SECTION_GAP = 16
HELP_H = 120
EVOLVE_BTN_H = 60
RESET_BTN_H = 40
BUTTON_VGAP = 10
BUTTONS_BLOCK_H = EVOLVE_BTN_H + BUTTON_VGAP + RESET_BTN_H + 30  # includes bottom breathing room

# ------------------------ PyGame Setup ------------------------
pygame.init()
screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
clock = pygame.time.Clock()
font = pygame.font.Font(None, 30)
small_font = pygame.font.Font(None, 24)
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

# Initialize CMA-ES
init_codes = np.random.randn(1, LATENT_DIM).astype(np.float32)
optimizer = CholeskyCMAES(
    space_dimen=LATENT_DIM,
    population_size=GRID * GRID,
    init_code=init_codes.copy(),
    init_sigma=EVOL_SIGMA,
)

# Population codes
POP_SIZE = GRID * GRID
current_codes = np.random.randn(POP_SIZE, LATENT_DIM).astype(np.float32)

# ------------------------ State ------------------------
current_images = []   # list[pygame.Surface]
image_rects = []      # list[pygame.Rect]
clicked_scores = [0.0] * POP_SIZE

# Left-panel dynamic rects (computed in layout_left_panel)
HELP_BOX = None
EVOLVE_BTN = None
RESET_BTN = None
mean_current_rect = None
mean_prev_rect = None
MEAN_TILE = None

current_mean_surface = None
prev_mean_surface = None
have_prev_mean = False

# ------------------------ Layout Helpers ------------------------
def layout_left_panel():
    """Compute left panel rects (help, mean tiles, buttons) and return nothing."""
    global HELP_BOX, EVOLVE_BTN, RESET_BTN
    global mean_current_rect, mean_prev_rect, MEAN_TILE

    # Help box (fixed height at top)
    HELP_BOX = pygame.Rect(LEFT_PAD, 30, LEFT_UI_W - 2 * LEFT_PAD, HELP_H)

    # Buttons block bottom-anchored
    buttons_top = SCREEN_H - BUTTONS_BLOCK_H
    EVOLVE_BTN = pygame.Rect(40, buttons_top, LEFT_UI_W - 80, EVOLVE_BTN_H)
    RESET_BTN = pygame.Rect(40, EVOLVE_BTN.bottom + BUTTON_VGAP, LEFT_UI_W - 80, RESET_BTN_H)

    # Middle zone between help and buttons
    mid_top = HELP_BOX.bottom + SECTION_GAP
    mid_bottom = EVOLVE_BTN.top - SECTION_GAP
    mid_h = max(0, mid_bottom - mid_top)

    # Labels + gap
    label_h = 22
    mean_gap = 18

    # Tile size bounded by vertical and horizontal budgets
    vertical_budget = mid_h - (mean_gap + 2 * (label_h + 6))
    horizontal_budget = LEFT_UI_W - 2 * LEFT_PAD
    MEAN_TILE = int(max(0, min(horizontal_budget, vertical_budget // 2)))

    mean_current_rect = pygame.Rect(0, 0, MEAN_TILE, MEAN_TILE)
    mean_prev_rect = pygame.Rect(0, 0, MEAN_TILE, MEAN_TILE)
    mean_current_rect.centerx = LEFT_UI_W // 2
    mean_prev_rect.centerx = LEFT_UI_W // 2
    mean_current_rect.top = mid_top + label_h + 6
    mean_prev_rect.top = mean_current_rect.bottom + mean_gap + label_h + 6

def layout_right_grid():
    """Compute right-panel grid rects and tile size."""
    global TILE, GRID_W, GRID_H, GRID_X, GRID_Y, image_rects
    # Available area on right
    grid_area_w = SCREEN_W - LEFT_UI_W - RIGHT_MARGIN - 20  # extra padding
    grid_area_h = SCREEN_H - TOP_MARGIN - BOTTOM_MARGIN
    tile_w = (grid_area_w - (GRID - 1) * GRID_GAP) // GRID
    tile_h = (grid_area_h - (GRID - 1) * GRID_GAP) // GRID
    TILE = int(min(tile_w, tile_h))
    GRID_W = GRID * TILE + (GRID - 1) * GRID_GAP
    GRID_H = GRID * TILE + (GRID - 1) * GRID_GAP
    GRID_X = SCREEN_W - RIGHT_MARGIN - GRID_W
    GRID_Y = (SCREEN_H - GRID_H) // 2

    # Compute rects
    rects = []
    for idx in range(POP_SIZE):
        r = idx // GRID
        c = idx % GRID
        x = GRID_X + c * (TILE + GRID_GAP)
        y = GRID_Y + r * (TILE + GRID_GAP)
        rects.append(pygame.Rect(x, y, TILE, TILE))
    image_rects = rects

# ------------------------ Image Helpers ------------------------
def tensor_to_surface(img_tensor: torch.Tensor, size=None) -> pygame.Surface:
    """
    Converts (3, H, W) tensor to pygame.Surface.
    Your code currently treats tensors as [0,1]*255 already; keeping same mapping.
    If your GAN outputs [-1,1], switch to: ((img + 1)/2)*255
    """
    img_np = img_tensor.permute(1, 2, 0).detach().cpu().numpy()
    img_np = (img_np * 255).clip(0, 255).astype(np.uint8)
    surf = pygame.surfarray.make_surface(img_np.swapaxes(0, 1))
    if size is not None:
        surf = pygame.transform.smoothscale(surf, (size, size))
    return surf

def generate_images():
    global current_images
    with torch.no_grad():
        lat = torch.from_numpy(current_codes).float().to(device)
        imgs = G.visualize(lat)
    current_images = [tensor_to_surface(imgs[i], TILE) for i in range(POP_SIZE)]

def get_optimizer_means():
    """Return (xmean_row, xold_row_or_None) with shape (1, D) each if present."""
    xmean = getattr(optimizer, "xmean", None)
    xold = getattr(optimizer, "xold", None)
    def to_row(v):
        if v is None:
            return None
        v = np.asarray(v, dtype=np.float32)
        return v[None, :] if v.ndim == 1 else v
    return to_row(xmean), to_row(xold)

def generate_mean_surfaces():
    global current_mean_surface, prev_mean_surface, have_prev_mean
    current_mean_surface = None
    prev_mean_surface = None
    have_prev_mean = False

    xmean, xold = get_optimizer_means()
    with torch.no_grad():
        if xmean is not None and MEAN_TILE and MEAN_TILE > 0:
            lat = torch.from_numpy(xmean).float().to(device)
            img = G.visualize(lat)[0]
            current_mean_surface = tensor_to_surface(img, MEAN_TILE)
        if xold is not None and MEAN_TILE and MEAN_TILE > 0:
            latp = torch.from_numpy(xold).float().to(device)
            imgp = G.visualize(latp)[0]
            prev_mean_surface = tensor_to_surface(imgp, MEAN_TILE)
            have_prev_mean = True

# ------------------------ Evolution + Reset ------------------------
def evolve_once():
    global current_codes, clicked_scores
    scores = np.array(clicked_scores, dtype=np.float32)
    if scores.sum() == 0:
        return
    current_codes = optimizer.step_simple(scores, current_codes)
    clicked_scores = [0.0] * POP_SIZE
    generate_images()
    generate_mean_surfaces()

def reset_latents():
    global current_codes, clicked_scores, optimizer
    init_codes = np.random.randn(1, LATENT_DIM).astype(np.float32)
    optimizer = CholeskyCMAES(
        space_dimen=LATENT_DIM,
        population_size=POP_SIZE,
        init_code=init_codes.copy(),
        init_sigma=2.0,
    )
    current_codes = np.random.randn(POP_SIZE, LATENT_DIM).astype(np.float32)
    clicked_scores = [0.0] * POP_SIZE
    generate_images()
    generate_mean_surfaces()

# ------------------------ Initial Layout & Render ------------------------
layout_left_panel()
layout_right_grid()
generate_images()
generate_mean_surfaces()

# ------------------------ Main Loop ------------------------
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_e:
                evolve_once()
            elif event.key == pygame.K_r:
                reset_latents()

        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            mx, my = event.pos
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
    help_lines = [
        f"Generative Gallery ({GRID}×{GRID})",
        "• Click tiles to toggle selection",
        "• Selected = score 1 (green); others = 0",
        "• E: evolve, R: reset",
    ]
    ty = HELP_BOX.y + 14
    for ln in help_lines:
        surf = font.render(ln, True, (220, 220, 230))
        screen.blit(surf, (HELP_BOX.x + 12, ty))
        ty += 28

    # Mean titles
    title_cur = small_font.render("Current mean (xmean)", True, (230, 230, 240))
    title_prev = small_font.render("Previous mean (xold)", True, (230, 230, 240))
    screen.blit(title_cur, title_cur.get_rect(midbottom=(LEFT_UI_W // 2, mean_current_rect.top - 6)))
    screen.blit(title_prev, title_prev.get_rect(midbottom=(LEFT_UI_W // 2, mean_prev_rect.top - 6)))

    # Mean frames & images
    pygame.draw.rect(screen, (60, 60, 70), mean_current_rect.inflate(8, 8), 2, border_radius=10)
    pygame.draw.rect(screen, (60, 60, 70), mean_prev_rect.inflate(8, 8), 2, border_radius=10)

    if current_mean_surface is not None and MEAN_TILE > 0:
        screen.blit(current_mean_surface, mean_current_rect)
    else:
        missing = small_font.render("No xmean", True, (200, 200, 210))
        screen.blit(missing, missing.get_rect(center=mean_current_rect.center))

    if have_prev_mean and (prev_mean_surface is not None) and MEAN_TILE > 0:
        screen.blit(prev_mean_surface, mean_prev_rect)
    else:
        note = small_font.render("No previous mean yet", True, (160, 160, 170))
        screen.blit(note, note.get_rect(center=mean_prev_rect.center))

    # Buttons (bottom)
    pygame.draw.rect(screen, (44, 88, 200), EVOLVE_BTN, border_radius=10)
    pygame.draw.rect(screen, (230, 230, 240), EVOLVE_BTN, 2, border_radius=10)
    txt = font.render("EVOLVE  (E)", True, (255, 255, 255))
    screen.blit(txt, txt.get_rect(center=EVOLVE_BTN.center))

    pygame.draw.rect(screen, (90, 30, 30), RESET_BTN, border_radius=8)
    pygame.draw.rect(screen, (230, 230, 240), RESET_BTN, 2, border_radius=8)
    txt2 = font.render("Reset Latents  (R)", True, (255, 255, 255))
    screen.blit(txt2, txt2.get_rect(center=RESET_BTN.center))

    # Selection count under help
    sel_ct = int(sum(clicked_scores))
    sel_text = font.render(f"Selected: {sel_ct}/{POP_SIZE}", True, (230, 230, 240))
    screen.blit(sel_text, (LEFT_PAD + 10, HELP_BOX.bottom + 8))

    # Right grid frame
    pygame.draw.rect(
        screen, (60, 60, 70),
        (GRID_X - 10, GRID_Y - 10, (GRID * TILE + (GRID - 1) * GRID_GAP) + 20,
         (GRID * TILE + (GRID - 1) * GRID_GAP) + 20),
        2, border_radius=12
    )

    # Draw gallery
    for i, (surf_img, rect) in enumerate(zip(current_images, image_rects)):
        screen.blit(surf_img, rect)
        if clicked_scores[i] > 0:
            pygame.draw.rect(screen, (0, 200, 0), rect, 3, border_radius=6)
        else:
            pygame.draw.rect(screen, (200, 200, 210), rect, 1, border_radius=6)

    pygame.display.flip()
    clock.tick(60)

pygame.quit()