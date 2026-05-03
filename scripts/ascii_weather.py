"""
===============================================================
🌴 BALI WEATHER STATION — ASCII WEATHER ANIMATOR 🌧️
===============================================================
Rainfall Prediction - Bali, Indonesia

A beautiful animated terminal weather visualizer that shows
predicted and actual weather conditions with:
  • Animated rain particles that fall in real-time
  • Dynamic cloud formations
  • Sunrise/sunset color gradients
  • Animated palm trees swaying in wind
  • Water ripple effects
  • Colored temperature/humidity gauges
  • Side-by-side predicted vs actual comparison

Controls:
  ENTER  → Next day
  s      → Auto-play (animated cycle)
  j      → Jump to date
  f      → Future forecast (any date)
  q      → Quit
"""

import pandas as pd
import numpy as np
import pickle
import os
import sys
import time
import random
import shutil
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, '..', 'data')

ESC = "\033["
RESET = f"{ESC}0m"
BOLD = f"{ESC}1m"
DIM = f"{ESC}2m"
ITALIC = f"{ESC}3m"
HIDE_CURSOR = f"{ESC}?25l"
SHOW_CURSOR = f"{ESC}?25h"

def rgb_fg(r, g, b): return f"{ESC}38;2;{r};{g};{b}m"
def rgb_bg(r, g, b): return f"{ESC}48;2;{r};{g};{b}m"
def move_to(row, col): return f"{ESC}{row};{col}H"

SKY_BLUE     = rgb_fg(135, 206, 235)
SKY_DARK     = rgb_fg(25, 25, 112)
CLOUD_WHITE  = rgb_fg(220, 220, 230)
CLOUD_GRAY   = rgb_fg(160, 160, 170)
CLOUD_DARK   = rgb_fg(100, 100, 115)
RAIN_LIGHT   = rgb_fg(100, 180, 255)
RAIN_MED     = rgb_fg(70, 130, 230)
RAIN_HEAVY   = rgb_fg(50, 80, 200)
SUN_YELLOW   = rgb_fg(255, 220, 50)
SUN_ORANGE   = rgb_fg(255, 165, 0)
SUN_RAY      = rgb_fg(255, 200, 80)
PALM_GREEN   = rgb_fg(34, 139, 34)
PALM_DARK    = rgb_fg(0, 100, 0)
TRUNK_BROWN  = rgb_fg(139, 90, 43)
WATER_BLUE   = rgb_fg(30, 100, 200)
WATER_CYAN   = rgb_fg(0, 200, 200)
GROUND_GREEN = rgb_fg(50, 120, 50)
GROUND_WET   = rgb_fg(40, 80, 40)
GOLD         = rgb_fg(255, 215, 0)
CORAL        = rgb_fg(255, 127, 80)
TEAL         = rgb_fg(0, 180, 180)
SOFT_WHITE   = rgb_fg(200, 200, 210)
BRIGHT_WHITE = rgb_fg(255, 255, 255)
CYAN_BRIGHT  = rgb_fg(0, 255, 255)
RED_BRIGHT   = rgb_fg(255, 80, 80)
GREEN_BRIGHT = rgb_fg(80, 255, 80)
YELLOW_BRIGHT= rgb_fg(255, 255, 80)
MAGENTA      = rgb_fg(200, 100, 255)
BOX_COLOR    = rgb_fg(80, 180, 220)
ACCENT       = rgb_fg(255, 180, 50)

def clear():
    os.system('cls' if os.name == 'nt' else 'clear')

def term_width():
    return shutil.get_terminal_size((80, 24)).columns


def make_sun(frame):
    """Animated sun with rotating rays."""
    rays = ['\\', '|', '/', '-', '\\', '|', '/', '-']
    offset = frame % 8
    r = rays[(0 + offset) % 8]
    r2 = rays[(2 + offset) % 8]
    r3 = rays[(4 + offset) % 8]
    r4 = rays[(6 + offset) % 8]
    return [
        f"          {SUN_RAY}{r}   {r2}{RESET}",
        f"        {SUN_RAY}{r4} {SUN_YELLOW}(  ){SUN_RAY} {r}{RESET}",
        f"          {SUN_RAY}{r3}   {r4}{RESET}",
    ]

def make_clouds_light(frame):
    """Gentle floating clouds."""
    shift = frame % 3
    spaces = " " * shift
    return [
        f"   {spaces}{CLOUD_WHITE}    .-~~~-.{RESET}",
        f"   {spaces}{CLOUD_WHITE} .-~       ~-.{RESET}",
        f"   {spaces}{CLOUD_WHITE}(    {DIM}~  ~{RESET}{CLOUD_WHITE}     ){RESET}",
        f"   {spaces}{CLOUD_WHITE} `-._______.-'{RESET}",
    ]

def make_clouds_heavy(frame):
    """Dark storm clouds with lightning."""
    lightning = ""
    if frame % 7 == 0:
        lightning = f"{YELLOW_BRIGHT}⚡{RESET}"
    elif frame % 11 == 0:
        lightning = f"{BRIGHT_WHITE}⚡{RESET}"
    shift = frame % 2
    s = " " * shift
    return [
        f"  {s}{CLOUD_DARK}   ▄▄▄███████▄▄▄{RESET}",
        f"  {s}{CLOUD_DARK} ▄█████████████████▄{RESET}",
        f"  {s}{CLOUD_GRAY}████{CLOUD_DARK}▓▓▓{CLOUD_GRAY}████{CLOUD_DARK}▓▓{CLOUD_GRAY}██████{RESET}  {lightning}",
        f"  {s}{CLOUD_GRAY} ▀███████████████▀{RESET}",
    ]

def make_clouds_medium(frame):
    """Medium clouds, partially covering sun."""
    shift = frame % 2
    s = " " * shift
    return [
        f"  {s}{CLOUD_WHITE}   .--~~~--.    {SUN_RAY}*{RESET}",
        f"  {s}{CLOUD_WHITE} -(         )  {SUN_RAY}/{RESET}",
        f"  {s}{CLOUD_WHITE}(    ~  ~     ){RESET}",
        f"  {s}{CLOUD_WHITE} -.____.___.-{RESET}",
    ]

def make_rain(intensity, width, height, frame):
    """Animated rain drops that actually fall down frame by frame."""
    lines = []
    if intensity <= 0:
        return ["" for _ in range(height)]

    if intensity > 25:
        chars = ['┃', '│', '|', '┃', '║']
        density = 0.35
        colors = [RAIN_HEAVY, RAIN_MED, RAIN_HEAVY]
    elif intensity > 12:
        chars = ['│', '|', ':', '│']
        density = 0.2
        colors = [RAIN_MED, RAIN_LIGHT, RAIN_MED]
    elif intensity > 4:
        chars = [':', "'", '.', ',']
        density = 0.12
        colors = [RAIN_LIGHT, RAIN_MED]
    else:
        chars = ['.', "'", ' ', ' ', ' ']
        density = 0.06
        colors = [RAIN_LIGHT]

    random.seed(frame * 7)
    for row in range(height):
        line = ""
        for col in range(width):
            # Create falling effect by using (row + frame) offset
            seed_val = (col * 31 + (row + frame) * 17) % 100
            if seed_val < density * 100:
                drop = chars[seed_val % len(chars)]
                color = colors[seed_val % len(colors)]
                line += f"{color}{drop}{RESET}"
            else:
                line += " "
        lines.append(line)
    return lines


def make_splash(intensity, width, frame):
    """Splash effects at ground level."""
    if intensity < 2:
        return f"  {GROUND_GREEN}{'━' * width}{RESET}"

    line = ""
    random.seed(frame * 13 + 99)
    for i in range(width):
        r = random.random()
        if intensity > 20 and r < 0.15:
            line += f"{WATER_CYAN}{'⌇' if frame % 2 == 0 else '∿'}{RESET}"
        elif intensity > 8 and r < 0.12:
            line += f"{WATER_BLUE}{'~' if frame % 2 == 0 else '∽'}{RESET}"
        elif intensity > 3 and r < 0.08:
            line += f"{WATER_CYAN}{'·' if frame % 2 == 0 else '˙'}{RESET}"
        elif intensity > 15:
            line += f"{WATER_BLUE}≈{RESET}"
        elif intensity > 5:
            line += f"{WATER_CYAN}~{RESET}"
        else:
            line += f"{GROUND_WET}_{RESET}"
    return f"  {line}"


def make_palm_tree(wind, frame):
    """Animated palm tree that sways with wind."""
    sway = int(wind * 0.8) if wind > 2 else 0
    lean = " " * sway
    tick = frame % 4

    if wind > 4:
        # Strong wind - heavy sway
        leaves = [
            [f"    {lean}  {PALM_GREEN}🌿  ~  🌿{RESET}",
             f"    {lean} {PALM_GREEN}~🌿~~~~🌿~{RESET}",
             f"    {lean}  {PALM_DARK}\\🌿||🌿/{RESET}"],
            [f"    {lean}   {PALM_GREEN}🌿~  🌿{RESET}",
             f"    {lean}  {PALM_GREEN}~🌿~~~🌿~~{RESET}",
             f"    {lean}  {PALM_DARK} \\🌿|🌿/{RESET}"],
        ]
    elif wind > 2:
        leaves = [
            [f"    {lean} {PALM_GREEN} 🌿  🌿{RESET}",
             f"    {lean}{PALM_GREEN} ~🌿~~🌿~{RESET}",
             f"    {lean} {PALM_DARK} \\🌿|🌿/{RESET}"],
            [f"    {lean}  {PALM_GREEN}🌿  🌿{RESET}",
             f"    {lean}{PALM_GREEN}  ~🌿~🌿~{RESET}",
             f"    {lean}  {PALM_DARK}\\🌿|🌿/{RESET}"],
        ]
    else:
        leaves = [
            [f"     {PALM_GREEN} 🌿 🌿{RESET}",
             f"    {PALM_GREEN} ~🌿~🌿~{RESET}",
             f"     {PALM_DARK} \\🌿🌿/{RESET}"],
            [f"     {PALM_GREEN}🌿  🌿{RESET}",
             f"    {PALM_GREEN}~🌿~~🌿{RESET}",
             f"     {PALM_DARK} \\🌿🌿/{RESET}"],
        ]

    trunk = [
        f"     {lean} {TRUNK_BROWN}  ║{RESET}",
        f"     {lean} {TRUNK_BROWN}  ║{RESET}",
        f"     {lean} {TRUNK_BROWN} ╚╝{RESET}",
    ]

    return leaves[tick % 2] + trunk


def gauge_bar(value, max_val, width=20, colors=None):
    """Create a colored gauge bar."""
    if colors is None:
        colors = [(0.3, GREEN_BRIGHT), (0.6, YELLOW_BRIGHT), (1.0, RED_BRIGHT)]

    filled = int(min(value / max_val, 1.0) * width)
    ratio = value / max_val if max_val > 0 else 0

    color = colors[0][1]
    for threshold, c in colors:
        if ratio <= threshold:
            color = c
            break
        color = c

    bar = f"{color}{'█' * filled}{DIM}{SOFT_WHITE}{'░' * (width - filled)}{RESET}"
    return bar


def weather_emoji(rain, rh, wind):
    """Get weather condition string."""
    if rain > 30:
        return f"⛈️  TROPICAL STORM"
    elif rain > 20:
        return f"🌧️  HEAVY DOWNPOUR"
    elif rain > 10:
        return f"🌧️  STEADY RAIN"
    elif rain > 5:
        return f"🌦️  RAIN SHOWERS"
    elif rain > 1:
        return f"🌤️  LIGHT DRIZZLE"
    elif rh > 85:
        return f"☁️  OVERCAST"
    elif rh > 75:
        return f"⛅ PARTLY CLOUDY"
    elif wind > 5:
        return f"💨 WINDY & CLEAR"
    else:
        return f"☀️  SUNNY & CLEAR"


# ═══════════════════════════════════════════
# FRAME RENDERERS
# ═══════════════════════════════════════════

def render_historical_frame(row, predicted_rain, day_num, total_days, frame):
    """Render a full animated frame for historical data."""
    date = row['DATE']
    actual = row['PRECTOTCORR']
    temp = row['T2M_MAX']
    temp_max = row['T2M_MAX']
    temp_min = row.get('T2M_MIN', temp_max - 4)  # fallback if column missing
    rh = row['RH2M']
    wind = row.get('WS2M', 2.5)  # WS2M dropped from model but may still be in data
    soil = row['GWETTOP']
    rain_display = predicted_rain  # Use predicted for visuals

    W = min(term_width() - 4, 76)
    inner = W - 4

    date_str = date.strftime('%A, %B %d, %Y') if hasattr(date, 'strftime') else str(date)
    icon = weather_emoji(rain_display, rh, wind)

    # Choose sky
    if rain_display > 15:
        sky = make_clouds_heavy(frame)
    elif rain_display > 3:
        sky = make_clouds_medium(frame)
    elif rain_display > 0.5:
        sky = make_clouds_light(frame)
    else:
        sky = make_sun(frame)

    rain_drops = make_rain(rain_display, 48, 4, frame)
    splash = make_splash(rain_display, 48, frame)
    palm = make_palm_tree(wind, frame)

    # ── Build frame ──
    L = []
    B = f"{BOX_COLOR}║{RESET}"
    TB = f"{BOX_COLOR}{'═' * inner}{RESET}"

    L.append(f"  {BOX_COLOR}╔{TB}╗{RESET}")
    L.append(f"  {B} {BOLD}{ACCENT}🌴 BALI WEATHER STATION{RESET}{' ' * (inner - 24)}{B}")
    L.append(f"  {B} {DIM}{SOFT_WHITE}Rainfall ML Predictor — NASA POWER Data{RESET}{' ' * (inner - 42)}{B}")
    L.append(f"  {BOX_COLOR}╠{TB}╣{RESET}")

    # Date & condition
    L.append(f"  {B} {BOLD}{BRIGHT_WHITE}📅 {date_str}{RESET}{' ' * max(1, inner - len(date_str) - 5)}{B}")
    L.append(f"  {B} {BOLD}{icon}{RESET}{' ' * max(1, inner - 20)}{B}")
    L.append(f"  {BOX_COLOR}╠{TB}╣{RESET}")

    # Sky scene
    for line in sky:
        L.append(f"  {B} {line}{' ' * 20}{B}")

    # Rain
    if rain_display > 0.5:
        for drop_line in rain_drops:
            L.append(f"  {B} {drop_line}{B}")

    # Palm tree (first 3 lines overlay)
    for pl in palm[:3]:
        L.append(f"  {B} {pl}{' ' * 20}{B}")

    # Splash/ground
    L.append(f"{splash}{' ' * max(1, W - 52)}{B}")

    L.append(f"  {BOX_COLOR}╠{TB}╣{RESET}")

    # ── Weather data panel ──
    temp_colors = [(0.35, TEAL), (0.6, GREEN_BRIGHT), (0.8, YELLOW_BRIGHT), (1.0, RED_BRIGHT)]
    rh_colors = [(0.4, YELLOW_BRIGHT), (0.7, TEAL), (1.0, CYAN_BRIGHT)]
    rain_colors = [(0.2, TEAL), (0.5, RAIN_LIGHT), (0.8, RAIN_MED), (1.0, RED_BRIGHT)]

    t_bar = gauge_bar(temp, 36, 18, temp_colors)
    h_bar = gauge_bar(rh, 100, 18, rh_colors)
    w_val = f"{wind:.1f} m/s"
    s_val = f"{soil:.2f}"

    L.append(f"  {B}  {BOLD}🌡️  Temp:{RESET}     {t_bar} {BOLD}{temp:.1f}°C{RESET}  ({temp_min:.0f}–{temp_max:.0f}°C) {B}")
    L.append(f"  {B}  {BOLD}💧 Humidity:{RESET}  {h_bar} {BOLD}{rh:.0f}%{RESET}              {B}")
    L.append(f"  {B}  {BOLD}💨 Wind:{RESET}      {w_val}        {BOLD}🌱 Soil:{RESET} {s_val}           {B}")

    L.append(f"  {BOX_COLOR}╠{TB}╣{RESET}")

    # ── Prediction comparison ──
    p_bar = gauge_bar(predicted_rain, 50, 20, rain_colors)
    a_bar = gauge_bar(actual, 50, 20, rain_colors)
    error = abs(actual - predicted_rain)

    if error < 2:
        acc_color = GREEN_BRIGHT
        acc_icon = "✅"
        acc_label = "EXCELLENT"
    elif error < 5:
        acc_color = YELLOW_BRIGHT
        acc_icon = "🟡"
        acc_label = "GOOD"
    elif error < 10:
        acc_color = CORAL
        acc_icon = "🟠"
        acc_label = "FAIR"
    else:
        acc_color = RED_BRIGHT
        acc_icon = "🔴"
        acc_label = "OFF"

    L.append(f"  {B}  {BOLD}🔮 PREDICTED:{RESET}  {p_bar} {BOLD}{predicted_rain:.1f} mm{RESET}        {B}")
    L.append(f"  {B}  {BOLD}📊 ACTUAL:{RESET}     {a_bar} {BOLD}{actual:.1f} mm{RESET}        {B}")
    L.append(f"  {B}  {BOLD}📏 ACCURACY:{RESET}   {acc_icon} {acc_color}{error:.1f} mm error ({acc_label}){RESET}       {B}")

    L.append(f"  {BOX_COLOR}╠{TB}╣{RESET}")

    # Progress bar
    progress = day_num / total_days
    bar_w = inner - 18
    filled = int(progress * bar_w)
    pbar = f"{ACCENT}{'█' * filled}{DIM}{SOFT_WHITE}{'░' * (bar_w - filled)}{RESET}"
    L.append(f"  {B}  {DIM}Day {day_num}/{total_days}{RESET} {pbar}  {B}")

    L.append(f"  {BOX_COLOR}╚{TB}╝{RESET}")
    L.append("")
    L.append(f"  {DIM}{SOFT_WHITE}[ENTER] Next  [s] Auto-play  [j] Jump  [f] Future  [q] Quit{RESET}")

    return "\n".join(L)


def render_future_frame(date, predicted_rain, features, frame):
    """Render animated frame for future prediction."""
    temp = features['T2M_MAX']
    temp_max = features['T2M_MAX']
    temp_min = features.get('T2M_MIN', temp_max - 4)  # estimated from climatology or fallback
    rh = features['RH2M']
    wind = features.get('WS2M', 2.5)  # default wind for visuals (not a model feature)
    soil = features['GWETTOP']
    season = {0: 'Transition', 1: 'Wet', 2: 'Dry'}[features['SEASON']]

    W = min(term_width() - 4, 76)
    inner = W - 4

    date_str = date.strftime('%A, %B %d, %Y') if hasattr(date, 'strftime') else str(date)
    icon = weather_emoji(predicted_rain, rh, wind)

    if predicted_rain > 15:
        sky = make_clouds_heavy(frame)
    elif predicted_rain > 3:
        sky = make_clouds_medium(frame)
    elif predicted_rain > 0.5:
        sky = make_clouds_light(frame)
    else:
        sky = make_sun(frame)

    rain_drops = make_rain(predicted_rain, 48, 4, frame)
    splash = make_splash(predicted_rain, 48, frame)
    palm = make_palm_tree(wind, frame)

    L = []
    B = f"{BOX_COLOR}║{RESET}"
    TB = f"{BOX_COLOR}{'═' * inner}{RESET}"

    L.append(f"  {BOX_COLOR}╔{TB}╗{RESET}")
    L.append(f"  {B} {BOLD}{GOLD}🔭 FUTURE FORECAST{RESET} — {ACCENT}Bali Weather Station{RESET}{' ' * (inner - 42)}{B}")
    L.append(f"  {B} {DIM}{SOFT_WHITE}Based on historical climatology + ML model{RESET}{' ' * (inner - 45)}{B}")
    L.append(f"  {BOX_COLOR}╠{TB}╣{RESET}")

    L.append(f"  {B} {BOLD}{BRIGHT_WHITE}📅 {date_str}{RESET}  {DIM}({season} Season){RESET}{' ' * max(1, inner - len(date_str) - len(season) - 18)}{B}")
    L.append(f"  {B} {BOLD}{icon}{RESET}{' ' * max(1, inner - 20)}{B}")
    L.append(f"  {BOX_COLOR}╠{TB}╣{RESET}")

    for line in sky:
        L.append(f"  {B} {line}{' ' * 20}{B}")

    if predicted_rain > 0.5:
        for drop_line in rain_drops:
            L.append(f"  {B} {drop_line}{B}")

    for pl in palm[:3]:
        L.append(f"  {B} {pl}{' ' * 20}{B}")

    L.append(f"{splash}{' ' * max(1, W - 52)}{B}")
    L.append(f"  {BOX_COLOR}╠{TB}╣{RESET}")

    temp_colors = [(0.35, TEAL), (0.6, GREEN_BRIGHT), (0.8, YELLOW_BRIGHT), (1.0, RED_BRIGHT)]
    rh_colors = [(0.4, YELLOW_BRIGHT), (0.7, TEAL), (1.0, CYAN_BRIGHT)]
    rain_colors = [(0.2, TEAL), (0.5, RAIN_LIGHT), (0.8, RAIN_MED), (1.0, RED_BRIGHT)]

    t_bar = gauge_bar(temp, 36, 18, temp_colors)
    h_bar = gauge_bar(rh, 100, 18, rh_colors)
    p_bar = gauge_bar(predicted_rain, 50, 20, rain_colors)

    L.append(f"  {B}  {BOLD}🌡️  Temp:{RESET}     {t_bar} {BOLD}{temp:.1f}°C{RESET}  ({temp_min:.0f}–{temp_max:.0f}°C) {B}")
    L.append(f"  {B}  {BOLD}💧 Humidity:{RESET}  {h_bar} {BOLD}{rh:.0f}%{RESET}              {B}")
    L.append(f"  {B}  {BOLD}💨 Wind:{RESET}      {wind:.1f} m/s        {BOLD}🌱 Soil:{RESET} {soil:.2f}           {B}")

    L.append(f"  {BOX_COLOR}╠{TB}╣{RESET}")
    L.append(f"  {B}  {BOLD}🔮 PREDICTED:{RESET}  {p_bar} {BOLD}{predicted_rain:.1f} mm/day{RESET}      {B}")
    L.append(f"  {B}  {DIM}{SOFT_WHITE}   (based on avg climate for this day of year){RESET}    {B}")

    L.append(f"  {BOX_COLOR}╚{TB}╝{RESET}")
    L.append("")
    L.append(f"  {DIM}{SOFT_WHITE}[ENTER] Another date  [b] Back to historical  [q] Quit{RESET}")

    return "\n".join(L)


# ═══════════════════════════════════════════
# INTRO ANIMATION
# ═══════════════════════════════════════════

def play_intro():
    """Animated intro sequence."""
    clear()
    frames = [
        f"""
{BOX_COLOR}
       ╔══════════════════════════════════════════════════════╗
       ║                                                      ║
       ║     {RESET}{SUN_YELLOW}        \\  |  /{RESET}{BOX_COLOR}                                ║
       ║     {RESET}{SUN_YELLOW}      -- {SUN_ORANGE}☀{SUN_YELLOW} --{RESET}{BOX_COLOR}                                ║
       ║     {RESET}{SUN_YELLOW}        /  |  \\{RESET}{BOX_COLOR}                                ║
       ║                                                      ║
       ║   {RESET}{BOLD}{ACCENT}🌴  B A L I   W E A T H E R   S T A T I O N  🌧️{RESET}{BOX_COLOR}   ║
       ║                                                      ║
       ║   {RESET}{SOFT_WHITE}  Rainfall Prediction using Machine Learning{RESET}{BOX_COLOR}     ║
       ║   {RESET}{DIM}{SOFT_WHITE}  Stacked Ensemble Model • NASA POWER Data{RESET}{BOX_COLOR}     ║
       ║                                                      ║
       ║   {RESET}{PALM_GREEN}  🌿🌿     {CLOUD_WHITE}☁    ☁       {PALM_GREEN}🌿🌿{RESET}{BOX_COLOR}              ║
       ║   {RESET}{TRUNK_BROWN}   ║║    {RAIN_LIGHT} ' .  : '     {TRUNK_BROWN}║║{RESET}{BOX_COLOR}               ║
       ║   {RESET}{WATER_CYAN} ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~{RESET}{BOX_COLOR}              ║
       ║                                                      ║
       ╚══════════════════════════════════════════════════════╝
{RESET}
""",
    ]
    print(frames[0])
    print(f"       {DIM}{SOFT_WHITE}Loading model & data...{RESET}", flush=True)


def play_loading(msg):
    """Animated loading dots."""
    for i in range(3):
        sys.stdout.write(f"\r       {DIM}{SOFT_WHITE}{msg}{'.' * (i+1)}{' ' * 3}{RESET}")
        sys.stdout.flush()
        time.sleep(0.3)
    print()


# ═══════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════

def main():
    print(HIDE_CURSOR, end="", flush=True)

    try:
        play_intro()

        # Load data
        play_loading("Loading cleaned dataset")
        df = pd.read_csv(os.path.join(DATA_DIR, 'bali_cleaned.csv'), parse_dates=['DATE'])
        df_unseen = df[df['YEAR'].between(2021, 2025)].copy()

        play_loading("Loading ML model")
        with open(os.path.join(DATA_DIR, 'best_model.pkl'), 'rb') as f:
            best = pickle.load(f)

        model = best['model']
        scaler = best['scaler']
        use_scaled = best['use_scaled']
        features = best['feature_names']

        play_loading("Generating predictions")
        X = df_unseen[features]
        X_input = scaler.transform(X) if use_scaled else X.values
        predictions = np.clip(model.predict(X_input), 0, None)
        df_unseen['Predicted'] = predictions
        total_days = len(df_unseen)

        print(f"\n       {GREEN_BRIGHT}✅ Ready! {total_days} days of data (2021–2025){RESET}")
        print(f"       {GREEN_BRIGHT}✅ Model: {best['model_name']}{RESET}")
        print(f"\n       {SOFT_WHITE}Press ENTER to launch...{RESET}", end="")
        input()

        # ── Main loop ──
        idx = 0
        auto_play = False
        frame = 0

        while idx < total_days:
            row = df_unseen.iloc[idx]
            pred = predictions[idx]

            clear()
            output = render_historical_frame(row, pred, idx + 1, total_days, frame)
            print(output, flush=True)
            frame += 1

            if auto_play:
                time.sleep(0.15)
                idx += 1
                frame += 1
                import select
                if select.select([sys.stdin], [], [], 0)[0]:
                    sys.stdin.readline()
                    auto_play = False
            else:
                print(SHOW_CURSOR, end="", flush=True)
                try:
                    cmd = input().strip().lower()
                except EOFError:
                    break
                print(HIDE_CURSOR, end="", flush=True)

                if cmd == 'q':
                    break
                elif cmd == 's':
                    auto_play = True
                    idx += 1
                elif cmd == 'j':
                    print(f"\n  Enter date (YYYY-MM-DD) or day# (1-{total_days}): ", end="")
                    jump = input().strip()
                    try:
                        if '-' in jump:
                            target = pd.Timestamp(jump)
                            match = df_unseen[df_unseen['DATE'] == target]
                            if len(match) > 0:
                                idx = df_unseen.index.get_loc(match.index[0])
                                if isinstance(idx, slice):
                                    idx = idx.start
                            else:
                                print(f"  Date not found. Press ENTER.")
                                input()
                        else:
                            idx = max(0, min(int(jump) - 1, total_days - 1))
                    except:
                        print(f"  Invalid. Press ENTER.")
                        input()
                elif cmd == 'f':
                    from future_predictor import load_predictor as fp_load, predict_date as fp_predict
                    fp = fp_load()
                    future_frame = 0
                    while True:
                        clear()
                        print(f"\n  {BOLD}{GOLD}🔭 FUTURE FORECAST MODE{RESET}")
                        print(f"  {SOFT_WHITE}Enter date (YYYY-MM-DD) or 'b' to go back: {RESET}", end="")
                        print(SHOW_CURSOR, end="", flush=True)
                        dinput = input().strip()
                        print(HIDE_CURSOR, end="", flush=True)
                        if dinput.lower() == 'b':
                            break
                        try:
                            result = fp_predict(dinput, fp)
                            # Show animated future frame
                            for f_tick in range(8):
                                clear()
                                output = render_future_frame(
                                    result['date'], result['predicted_rainfall_mm'],
                                    result['features'], future_frame + f_tick
                                )
                                print(output, flush=True)
                                time.sleep(0.15)
                            # Wait for input
                            print(SHOW_CURSOR, end="", flush=True)
                            back = input().strip().lower()
                            print(HIDE_CURSOR, end="", flush=True)
                            future_frame += 8
                            if back == 'b':
                                break
                            elif back == 'q':
                                return
                        except Exception as e:
                            print(f"  {RED_BRIGHT}Error: {e}{RESET}")
                            print(f"  Use YYYY-MM-DD format. Press ENTER.")
                            input()
                else:
                    idx += 1

        # ── End screen ──
        clear()
        from sklearn.metrics import r2_score, mean_squared_error
        r2 = r2_score(df_unseen['PRECTOTCORR'], predictions)
        rmse = np.sqrt(mean_squared_error(df_unseen['PRECTOTCORR'], predictions))

        print(f"""
{BOX_COLOR}
       ╔══════════════════════════════════════════════════════╗
       ║                                                      ║
       ║   {RESET}{BOLD}{ACCENT}🌧️  SESSION COMPLETE  🌴{RESET}{BOX_COLOR}                         ║
       ║                                                      ║
       ║   {RESET}{SOFT_WHITE}Days explored:  {idx + 1}{RESET}{BOX_COLOR}{' ' * (38 - len(str(idx+1)))}║
       ║   {RESET}{SOFT_WHITE}R² Score:       {r2:.4f}{RESET}{BOX_COLOR}                              ║
       ║   {RESET}{SOFT_WHITE}RMSE:           {rmse:.2f} mm{RESET}{BOX_COLOR}                            ║
       ║                                                      ║
       ║   {RESET}{DIM}{SOFT_WHITE}Thank you for using Bali Weather Station!{RESET}{BOX_COLOR}       ║
       ║   {RESET}{DIM}{SOFT_WHITE}Built with 🌴 for BCV605A{RESET}{BOX_COLOR}                        ║
       ║                                                      ║
       ╚══════════════════════════════════════════════════════╝
{RESET}
""")

    finally:
        print(SHOW_CURSOR, end="", flush=True)


if __name__ == "__main__":
    main()