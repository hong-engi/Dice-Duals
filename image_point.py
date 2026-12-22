from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pygame as pg


BG = (24, 26, 32)
PANEL = (32, 36, 46)
TEXT = (232, 236, 244)
MUTED = (165, 173, 190)
POINT = (255, 118, 118)
POINT_SEL = (255, 226, 120)


class ImagePointPicker:
    def __init__(self, image_path: Path, out_path: Path) -> None:
        pg.init()
        pg.display.set_caption("Image Point Picker")
        self.clock = pg.time.Clock()
        self.font = pg.font.SysFont("malgungothic", 16)
        self.small = pg.font.SysFont("malgungothic", 14)

        self.image_path = image_path
        self.out_path = out_path
        raw_image = pg.image.load(str(image_path))
        self.img_w, self.img_h = raw_image.get_size()

        info = pg.display.Info()
        max_w = max(800, min(1600, info.current_w - 80))
        max_h = max(600, min(1000, info.current_h - 120))
        fit = min(max_w / float(self.img_w), max_h / float(self.img_h), 1.0)
        self.base_zoom = max(0.1, fit)
        self.zoom = self.base_zoom
        self.min_zoom = max(0.05, self.base_zoom * 0.2)
        self.max_zoom = max(4.0, self.base_zoom * 24.0)

        self.screen_w = max(800, int(self.img_w * self.base_zoom))
        self.screen_h = max(600, int(self.img_h * self.base_zoom))
        self.screen = pg.display.set_mode((self.screen_w, self.screen_h), pg.RESIZABLE)
        self.image = raw_image.convert_alpha()
        self.offset = pg.Vector2(
            (self.screen_w - (self.img_w * self.zoom)) * 0.5,
            (self.screen_h - (self.img_h * self.zoom)) * 0.5,
        )

        self.points: list[dict[str, Any]] = []
        self.selected_idx = -1
        self.dragging_view = False
        self.last_mouse = (0, 0)
        self.status = "Left click: add/select | Right click/Delete: remove | Wheel: zoom | MMB drag: pan | S: save"

    def run(self) -> None:
        running = True
        while running:
            for event in pg.event.get():
                if event.type == pg.QUIT:
                    running = False
                    continue
                if event.type == pg.VIDEORESIZE:
                    self._resize(event.w, event.h)
                    continue
                if event.type == pg.MOUSEBUTTONDOWN:
                    if event.button == 1:
                        self._handle_left_click(event.pos)
                    elif event.button == 2:
                        self.dragging_view = True
                        self.last_mouse = event.pos
                    elif event.button == 3:
                        self._remove_nearest(event.pos)
                    elif event.button in (4, 5):
                        zoom_in = event.button == 4
                        self._zoom_at(event.pos, 1.1 if zoom_in else (1.0 / 1.1))
                    continue
                if event.type == pg.MOUSEBUTTONUP and event.button == 2:
                    self.dragging_view = False
                    continue
                if event.type == pg.MOUSEMOTION:
                    if self.dragging_view:
                        dx = event.pos[0] - self.last_mouse[0]
                        dy = event.pos[1] - self.last_mouse[1]
                        self.offset.x += dx
                        self.offset.y += dy
                        self.last_mouse = event.pos
                    continue
                if event.type == pg.MOUSEWHEEL:
                    mouse = pg.mouse.get_pos()
                    self._zoom_at(mouse, 1.1 if event.y > 0 else (1.0 / 1.1))
                    continue
                if event.type == pg.KEYDOWN:
                    if event.key in (pg.K_ESCAPE, pg.K_q):
                        running = False
                    elif event.key == pg.K_s:
                        self._save()
                    elif event.key in (pg.K_DELETE, pg.K_BACKSPACE):
                        self._remove_selected()
                    elif event.key == pg.K_z:
                        self._undo_last()
                    elif event.key == pg.K_r:
                        self._reset_view()
                    elif event.key == pg.K_c:
                        self._print_selected()
                    continue

            self._draw()
            pg.display.flip()
            self.clock.tick(60)

        pg.quit()

    def _resize(self, w: int, h: int) -> None:
        self.screen_w = max(640, int(w))
        self.screen_h = max(480, int(h))
        self.screen = pg.display.set_mode((self.screen_w, self.screen_h), pg.RESIZABLE)

    def _reset_view(self) -> None:
        self.zoom = self.base_zoom
        self.offset = pg.Vector2(
            (self.screen_w - (self.img_w * self.zoom)) * 0.5,
            (self.screen_h - (self.img_h * self.zoom)) * 0.5,
        )

    def _img_to_screen(self, x: float, y: float) -> tuple[float, float]:
        return (self.offset.x + (x * self.zoom), self.offset.y + (y * self.zoom))

    def _screen_to_img(self, sx: float, sy: float) -> tuple[float, float]:
        return ((sx - self.offset.x) / self.zoom, (sy - self.offset.y) / self.zoom)

    def _zoom_at(self, pos: tuple[int, int], factor: float) -> None:
        before_x, before_y = self._screen_to_img(float(pos[0]), float(pos[1]))
        new_zoom = max(self.min_zoom, min(self.max_zoom, self.zoom * factor))
        if abs(new_zoom - self.zoom) < 1e-9:
            return
        self.zoom = new_zoom
        self.offset.x = float(pos[0]) - (before_x * self.zoom)
        self.offset.y = float(pos[1]) - (before_y * self.zoom)

    def _nearest_point_index(self, pos: tuple[int, int], max_dist: float = 16.0) -> int:
        best_i = -1
        best_d2 = max_dist * max_dist
        for i, p in enumerate(self.points):
            sx, sy = self._img_to_screen(float(p["x"]), float(p["y"]))
            dx = float(pos[0]) - sx
            dy = float(pos[1]) - sy
            d2 = (dx * dx) + (dy * dy)
            if d2 <= best_d2:
                best_d2 = d2
                best_i = i
        return best_i

    def _clamp_img(self, x: float, y: float) -> tuple[int, int]:
        xi = int(round(x))
        yi = int(round(y))
        xi = max(0, min(self.img_w - 1, xi))
        yi = max(0, min(self.img_h - 1, yi))
        return xi, yi

    def _handle_left_click(self, pos: tuple[int, int]) -> None:
        near = self._nearest_point_index(pos, max_dist=18.0)
        if near >= 0:
            self.selected_idx = near
            sel = self.points[near]
            self.status = f"Selected {sel['name']} = ({sel['x']}, {sel['y']})"
            return

        ix, iy = self._screen_to_img(float(pos[0]), float(pos[1]))
        if ix < 0 or iy < 0 or ix >= self.img_w or iy >= self.img_h:
            self.status = "Click inside image."
            return
        x, y = self._clamp_img(ix, iy)
        name = f"p{len(self.points) + 1}"
        self.points.append({"name": name, "x": x, "y": y})
        self.selected_idx = len(self.points) - 1
        self.status = f"Added {name} = ({x}, {y})"
        print(f"{name} = ({x}, {y})")

    def _remove_nearest(self, pos: tuple[int, int]) -> None:
        idx = self._nearest_point_index(pos, max_dist=20.0)
        if idx < 0:
            return
        removed = self.points.pop(idx)
        if self.selected_idx >= len(self.points):
            self.selected_idx = len(self.points) - 1
        self.status = f"Removed {removed['name']} = ({removed['x']}, {removed['y']})"

    def _remove_selected(self) -> None:
        if not (0 <= self.selected_idx < len(self.points)):
            return
        removed = self.points.pop(self.selected_idx)
        self.selected_idx = min(self.selected_idx, len(self.points) - 1)
        self.status = f"Removed {removed['name']} = ({removed['x']}, {removed['y']})"

    def _undo_last(self) -> None:
        if not self.points:
            return
        removed = self.points.pop()
        self.selected_idx = len(self.points) - 1
        self.status = f"Undo {removed['name']} = ({removed['x']}, {removed['y']})"

    def _save(self) -> None:
        payload = {
            "image": str(self.image_path),
            "size": {"width": self.img_w, "height": self.img_h},
            "points": self.points,
        }
        self.out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        self.status = f"Saved: {self.out_path}"
        print(f"[saved] {self.out_path}")

    def _print_selected(self) -> None:
        if not (0 <= self.selected_idx < len(self.points)):
            self.status = "No selected point."
            return
        p = self.points[self.selected_idx]
        txt = f"{p['name']} = ({p['x']}, {p['y']})"
        self.status = txt
        print(txt)

    def _draw(self) -> None:
        self.screen.fill(BG)

        draw_w = max(1, int(round(self.img_w * self.zoom)))
        draw_h = max(1, int(round(self.img_h * self.zoom)))
        scaled = pg.transform.smoothscale(self.image, (draw_w, draw_h))
        self.screen.blit(scaled, (int(round(self.offset.x)), int(round(self.offset.y))))

        for i, p in enumerate(self.points):
            sx, sy = self._img_to_screen(float(p["x"]), float(p["y"]))
            color = POINT_SEL if i == self.selected_idx else POINT
            pg.draw.circle(self.screen, color, (int(round(sx)), int(round(sy))), 6)
            pg.draw.circle(self.screen, (20, 20, 24), (int(round(sx)), int(round(sy))), 6, width=1)
            label = f"{p['name']} ({p['x']}, {p['y']})"
            self.screen.blit(self.small.render(label, True, color), (int(round(sx)) + 10, int(round(sy)) - 10))

        mx, my = pg.mouse.get_pos()
        ix, iy = self._screen_to_img(float(mx), float(my))
        if 0 <= ix < self.img_w and 0 <= iy < self.img_h:
            cx, cy = self._clamp_img(ix, iy)
            mouse_txt = f"mouse: ({cx}, {cy})"
        else:
            mouse_txt = "mouse: (out)"

        panel = pg.Rect(10, 10, self.screen_w - 20, 84)
        pg.draw.rect(self.screen, PANEL, panel, border_radius=8)
        pg.draw.rect(self.screen, (78, 92, 122), panel, width=2, border_radius=8)
        top = (
            f"{self.image_path.name} | {self.img_w}x{self.img_h} | zoom {self.zoom:.3f}x | "
            f"points {len(self.points)} | {mouse_txt}"
        )
        self.screen.blit(self.font.render(top, True, TEXT), (panel.x + 10, panel.y + 9))
        self.screen.blit(self.small.render(self.status, True, MUTED), (panel.x + 10, panel.y + 34))
        controls = "LMB add/select, RMB remove, MMB pan, Wheel zoom, C print, S save, Z undo, R reset, Esc quit"
        self.screen.blit(self.small.render(controls, True, MUTED), (panel.x + 10, panel.y + 56))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pick exact image points with zoom/pan.")
    parser.add_argument("image", type=str, help="Path to image file (e.g., images/effects/hammer_hitting.png)")
    parser.add_argument(
        "--out",
        type=str,
        default="coords_points.json",
        help="Output json path (default: coords_points.json)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    picker = ImagePointPicker(image_path=image_path, out_path=Path(args.out))
    picker.run()


if __name__ == "__main__":
    main()
