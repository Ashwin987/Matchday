# Player photos

No photos are fetched or shipped with the app. Without a photo, a player's card shows his initials on his club's kit colours.

Only add images you hold a licence to use, for example from a club media department, a photo agency, or a data provider whose
licence includes headshots. Keep the licence terms and credit line with your records.

- Name each file by player_id: `<player_id>.jpg`, `<player_id>.png` or `<player_id>.webp` (for example `123761.jpg`).
- Recommended size: 400 x 400 pixels, square, face centred.
- The app (PhotoSlot) and the PNG cards (`python src/viz/game_card.py`) use the file automatically if it exists.
- `data/market/photo_checklist.csv` lists every player with a game card and whether a photo exists (rebuilt by `python src/viz/game_card.py`).
