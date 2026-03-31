from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from io import BytesIO

from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class MembershipCard:
    png_bytes: bytes


class CardGenerator:
    BG = "#1a3a2a"
    WHITE = "#ffffff"

    def generate(self, member_name: str) -> MembershipCard:
        w, h = 900, 540
        img = Image.new("RGB", (w, h), self.BG)
        d = ImageDraw.Draw(img)

        title_font = self._font(bold=True, size=54)
        body_font = self._font(bold=False, size=26)
        small_font = self._font(bold=False, size=22)

        d.text((56, 52), "Ai Golf Brain", fill=self.WHITE, font=title_font)
        d.text((56, 120), "Powered by Knowledge – Love Your Game", fill=self.WHITE, font=body_font)

        d.text((56, 220), "Member", fill=self.WHITE, font=small_font)
        d.text((56, 252), member_name or "Member", fill=self.WHITE, font=body_font)

        d.text((56, 320), "Member since", fill=self.WHITE, font=small_font)
        d.text((56, 352), date.today().isoformat(), fill=self.WHITE, font=body_font)

        # Simple golf flag icon (right side)
        self._draw_flag(d, x=w - 220, y=220)

        # Footer
        d.text((56, h - 70), "Love Your Game", fill=self.WHITE, font=body_font)

        buf = BytesIO()
        img.save(buf, format="PNG")
        return MembershipCard(png_bytes=buf.getvalue())

    def _draw_flag(self, d: ImageDraw.ImageDraw, x: int, y: int) -> None:
        # Pole
        d.rounded_rectangle([x, y, x + 10, y + 190], radius=5, fill=self.WHITE)
        # Flag
        d.polygon([(x + 10, y + 18), (x + 140, y + 44), (x + 10, y + 72)], fill=self.WHITE)
        # Hole (circle)
        d.ellipse([x - 30, y + 190, x + 70, y + 240], outline=self.WHITE, width=4)
        # Ground line
        d.line([x - 60, y + 240, x + 180, y + 240], fill=self.WHITE, width=4)

    def _font(self, bold: bool, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        # Best-effort fonts: DejaVu is commonly available; fallback to default.
        candidates = (
            ["DejaVuSans-Bold.ttf", "Arial.ttf"] if bold else ["DejaVuSans.ttf", "Arial.ttf"]
        )
        for name in candidates:
            try:
                return ImageFont.truetype(name, size=size)
            except Exception:
                continue
        return ImageFont.load_default()

