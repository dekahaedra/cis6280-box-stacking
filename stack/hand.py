"""Names of the hand's collision geoms whose centres are the 22 hand points the world model reads (with the pinky metacarpal, added last)."""
FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')
HAND_GEOMS = ('right_hand_C_MC', 'right_thumb_MC', 'right_thumb_PP', 'right_thumb_DP', *(f'right_{finger}_{link}' for finger in FINGERS[1:] for link in ('PP', 'MP', 'DP')))
