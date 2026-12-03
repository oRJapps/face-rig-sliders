# SPDX-License-Identifier: GPL-2.0-or-later
# face_rig_sliders.py
# Summary: Blender add-on that turns a Fortnite-style armature (FACIAL_* bones + UE body bones) into a
#          posable character: expression/body/finger sliders, coloured joint rings, IK hand/foot handles
#          with automatic FK/IK switching, jiggle physics for dyn_* bones, a preset shelf and a render camera.
# Last modified: 2026-10-25 — v33
# v33 2026-10-25: thumbnail "Bust up" shot + character place left/center/right (keeps the background's centre visible)
# v32 2026-10-25: "Character size" slider: a bigger character against the background (head stays in, legs may run off)
# v31 2026-10-24: OK saves with the hand-set camera/character place (that size as-is, the other size matched to it)
# v30 2026-10-24: moving the character by hand also keeps the framing (its place in the picture is the owner's choice)
# v29 2026-10-24: a hand-moved camera is kept: following the character turns off by itself ("Follow the character" toggle)
# v28 2026-10-24: live re-framing also works in files left in thumbnail mode by an older version (view taken from the panel)
# v27 2026-10-24: thumbnail mode follows the character: pose/position changes re-frame camera, lights and 3D preview
# v26 2026-10-24: OK makes and saves all 5 UEFN pictures (portrait/landscape x with logo/art-only + logo 1440x608) and checks them
# v25 2026-10-24: thumbnail background + logo also shown in the 3D view (camera-attached, render-hidden); CPU compositor; softer lights
# v24 2026-10-24: Shelf "UEFN Thumbnail": portrait 1440x1920 / landscape 1920x1080 / logo 1440x608 (Epic sizes),
#                 untouched background + logo in the compositor, lights matched to the background, auto framing
# v23 2026-10-24: face sliders also on the older ~20-bone face rig (L_eye, L_lip_corner, C_jaw...), eyelids swing round the eye
# v22 2026-10-24: FortnitePorting rigs: turn order by meaning (not axis letter); driver formulas kept under 255 chars
# v21 2026-10-22: removed the Garden, Forest, Beach and Ruins backdrops (old files fall back cleanly)
# v1-v20: sliders as drivers, expression/pose/gesture shelf (Kiss, Blow kiss 1/2), fingers, IK/FK, physics, auto rig rebuild, camera shots/sizes/Transparent, studio + random backdrops (Hearts, pastel Roses, bright Diamonds, Speed lines) (details condensed)

bl_info = {
    "name": "Face Rig Sliders",
    "author": "XRJX",
    "version": (33, 0, 0),
    "blender": (4, 2, 0),
    "location": "3D View > Sidebar (N) > Face Sliders",
    "description": "Auto-builds expression, pose and finger sliders, IK handles and jiggle physics for Fortnite-style armatures",
    "category": "Rigging",
}

import json
import math
import os
import shutil
import time
import random

import bmesh
import bpy
import numpy as np
from bpy.app.handlers import persistent
from mathutils import Euler, Matrix, Quaternion, Vector

PREFIX = "fs_"
META_KEY = "fs_meta"
RIG_VERSION = 11  # bump when the built rig changes; older rigs in a .blend are rebuilt on load
PRESET_KEY = "fs_user_presets"
REF_EYE_DIST = 0.054  # eye distance (m) the face movement amounts were tuned on
CTRL_COLL, MCH_COLL, WGT_COLL = "FS Controls", "FS Mechanism", "FS_Widgets"
README_NAME = "Face Rig Sliders - README"
CREATED_PREFIXES = ("MCH_ik_", "FS_follow_", "IK_")

UP, DOWN = (0, 0, 1), (0, 0, -1)
OUT, IN = (1, 0, 0), (-1, 0, 0)          # outward / inward for the L side (mirrored for R)
FWD, BACK = (0, -1, 0), (0, 1, 0)        # characters face -Y


# Motion helpers
# ("rot", bone, axis, deg)  axis in armature space        ("loc", bone, dir, meters)
# ("hinge", bone, (parent, child), deg)  bend axis from the joint's rest angle
# ("curl", bone, None, deg)  bend toward the palm    ("spread", bone, None, deg)  turn around the palm normal
# ("twist", bone, None, deg) turn around the limb direction
# {S}/{s} in a bone name = L/R or l/r. Sided sliders get one copy per side; centre sliders mirror {S} bones.

def rot(bone, axis, deg):
    return ("rot", bone, axis, deg)


def loc(bone, vec, meters):
    return ("loc", bone, vec, meters)


def kind(k, bone, deg):
    return (k, bone, None, deg)


def lid(bones, axis, deg):
    return [rot(b, axis, deg) for b in bones]


def finger(name, degs=(75, 95, 70)):
    return [kind("curl", f"{name}_0{i + 1}_{{s}}", d) for i, d in enumerate(degs)]


THUMB_DEGS = (20, 35, 45)
FINGERS = ("index", "middle", "ring", "pinky")
UPPER_LID = ("FACIAL_{S}_EyelidUpperA", "FACIAL_{S}_EyelidUpperB")
LOWER_LID = ("FACIAL_{S}_EyelidLowerA", "FACIAL_{S}_EyelidLowerB")
BROW = ("FACIAL_{S}_ForeheadIn", "FACIAL_{S}_ForeheadMid", "FACIAL_{S}_ForeheadOut")


# Slider definitions (order = panel order)

SLIDERS = [
    # Eyes
    dict(key="blink", label="Blink", group="Eyes", sided=True,
         motions=lid(UPPER_LID, OUT, 41) + lid(LOWER_LID, IN, 5)),
    dict(key="upper_lid", label="Upper lid up", group="Eyes", sided=True,
         motions=lid(UPPER_LID, IN, 10)),
    dict(key="lower_lid", label="Lower lid", group="Eyes", sided=True,
         motions=lid(LOWER_LID, IN, 12)),
    dict(key="wide", label="Wide", group="Eyes", sided=True,
         motions=lid(UPPER_LID, IN, 14) + lid(LOWER_LID, OUT, 5)),
    dict(key="squint", label="Squint", group="Eyes", sided=True,
         motions=lid(LOWER_LID, IN, 10) + lid(UPPER_LID, OUT, 8)
         + [loc("FACIAL_{S}_EyesackLower", UP, 0.002), loc("FACIAL_{S}_CheekOuter", UP, 0.002)]),
    dict(key="look_lr", label="Look left-right", group="Eyes", lo=-1.0,
         desc="+ = character looks to its own left (your right when facing it)",
         motions=[rot("FACIAL_L_Eye", UP, 25), rot("FACIAL_R_Eye", UP, 25)]),
    dict(key="look_ud", label="Look up-down", group="Eyes", lo=-1.0, desc="+ = look up",
         motions=[rot("FACIAL_L_Eye", IN, 20), rot("FACIAL_R_Eye", IN, 20)] + lid(UPPER_LID, IN, 6)),
    # Brows
    dict(key="brow_up", label="Brow up", group="Brows", sided=True,
         motions=[loc(b, UP, 0.007) for b in BROW] + [loc("FACIAL_{S}_EyesackUpper", UP, 0.003),
                                                      loc("FACIAL_{S}_EyelidUpperFurrow", UP, 0.002)]),
    dict(key="brow_down", label="Brow down", group="Brows", sided=True,
         motions=[loc(b, DOWN, 0.006) for b in BROW] + [loc("FACIAL_{S}_ForeheadIn", IN, 0.003),
                                                        loc("FACIAL_{S}_EyesackUpper", DOWN, 0.003)]),
    dict(key="brow_sad", label="Inner brow up", group="Brows", sided=True,
         motions=[loc("FACIAL_{S}_ForeheadIn", UP, 0.007), loc("FACIAL_{S}_ForeheadMid", UP, 0.003)]),
    # Mouth
    dict(key="jaw_open", label="Jaw open", group="Mouth",
         motions=[rot("FACIAL_C_Jaw", OUT, 22), rot("FACIAL_C_LowerLipRotation", OUT, 22)]),
    dict(key="smile", label="Smile", group="Mouth", sided=True,
         motions=[loc("FACIAL_{S}_LipCorner", (0.6, 0.3, 0.75), 0.013),
                  loc("FACIAL_{S}_LipUpperOuter", (0.5, 0.3, 0.8), 0.006),
                  loc("FACIAL_{S}_LipLowerOuter", (0.6, 0.3, 0.7), 0.006),
                  loc("FACIAL_{S}_CheekOuter", UP, 0.003), loc("FACIAL_{S}_CheekLower", UP, 0.003),
                  loc("FACIAL_{S}_NasolabialBulge", (0.3, -0.5, 0.8), 0.004),
                  loc("FACIAL_{S}_EyesackLower", UP, 0.0015)]),
    dict(key="frown", label="Frown", group="Mouth", sided=True,
         motions=[loc("FACIAL_{S}_LipCorner", (0.15, 0, -1), 0.006),
                  loc("FACIAL_{S}_LipLowerOuter", DOWN, 0.002)]),
    dict(key="pucker", label="Pucker", group="Mouth",
         motions=[loc("FACIAL_{S}_LipCorner", (-0.8, -0.6, 0), 0.014),
                  loc("FACIAL_C_MouthUpper", FWD, 0.005), loc("FACIAL_C_MouthLower", FWD, 0.005),
                  loc("FACIAL_C_LipUpper", (0, -0.9, -0.3), 0.011), loc("FACIAL_C_LipLower", (0, -0.9, 0.3), 0.011),
                  loc("FACIAL_{S}_LipUpper", (-0.4, -0.9, -0.2), 0.009),
                  loc("FACIAL_{S}_LipLower", (-0.4, -0.9, 0.2), 0.009),
                  loc("FACIAL_{S}_LipUpperOuter", (-0.6, -0.8, 0), 0.006),
                  loc("FACIAL_{S}_LipLowerOuter", (-0.6, -0.8, 0), 0.006)]),
    dict(key="lip_up", label="Upper lip up", group="Mouth",
         motions=[loc("FACIAL_C_LipUpper", UP, 0.003), loc("FACIAL_{S}_LipUpper", UP, 0.003)]),
    dict(key="lip_down", label="Lower lip down", group="Mouth",
         motions=[loc("FACIAL_C_LipLower", DOWN, 0.003), loc("FACIAL_{S}_LipLower", DOWN, 0.003)]),
    dict(key="mouth_lr", label="Mouth left-right", group="Mouth", lo=-1.0,
         desc="+ = mouth slides to the character's own left",
         motions=[loc("FACIAL_C_MouthUpper", OUT, 0.008), loc("FACIAL_C_MouthLower", OUT, 0.008)]),
    dict(key="tongue", label="Tongue out", group="Mouth",
         motions=[loc("FACIAL_C_Tongue1", FWD, 0.02), rot("FACIAL_C_Tongue1", OUT, 10)]),
    # Cheeks
    dict(key="puff", label="Cheek puff", group="Cheeks",
         motions=[loc("FACIAL_{S}_CheekLower", (0.95, -0.3, 0), 0.006),
                  loc("FACIAL_{S}_NasolabialBulge", (0.8, -0.6, 0), 0.004),
                  loc("FACIAL_{S}_CheekOuter", OUT, 0.003)]),
    dict(key="cheek_raise", label="Cheek raise", group="Cheeks", sided=True,
         motions=[loc("FACIAL_{S}_CheekOuter", UP, 0.004), loc("FACIAL_{S}_CheekInner", UP, 0.003),
                  loc("FACIAL_{S}_NasolabialBulge", UP, 0.003), loc("FACIAL_{S}_EyesackLower", UP, 0.002)]),
    dict(key="sneer", label="Sneer", group="Cheeks", sided=True,
         motions=[loc("FACIAL_{S}_Nostril", UP, 0.003), loc("FACIAL_{S}_NasolabialFurrow", UP, 0.003),
                  loc("FACIAL_{S}_LipUpper", UP, 0.003)]),
    # Head
    dict(key="head_nod", label="Head up-down", group="Head", lo=-1.0, desc="+ = look down",
         motions=[rot("head", OUT, 20), rot("neck_02", OUT, 8)]),
    dict(key="head_turn", label="Head turn", group="Head", lo=-1.0,
         desc="+ = turn to the character's own left",
         motions=[rot("head", UP, 35), rot("neck_01", UP, 10)]),
    dict(key="head_tilt", label="Head tilt", group="Head", lo=-1.0,
         desc="+ = tilt toward the character's own left shoulder",
         motions=[rot("head", BACK, 20), rot("neck_01", BACK, 6)]),
    # Torso
    dict(key="torso_bend", label="Bend forward", group="Torso", lo=-1.0,
         motions=[rot(b, OUT, 10) for b in ("spine_02", "spine_03", "spine_04")]),
    dict(key="torso_twist", label="Twist", group="Torso", lo=-1.0,
         motions=[rot(b, UP, 12) for b in ("spine_02", "spine_03", "spine_04")]),
    dict(key="torso_side", label="Side bend", group="Torso", lo=-1.0,
         motions=[rot(b, BACK, 8) for b in ("spine_02", "spine_03", "spine_04")]),
    # Arms
    dict(key="shoulder", label="Shoulder up", group="Arm {S}", sided=True, lo=-0.5,
         motions=[rot("clavicle_{s}", FWD, 20)]),
    dict(key="arm_raise", label="Raise", group="Arm {S}", sided=True, lo=-0.5, hi=1.5,
         desc="0.45 = T-pose, -0.45 = arm down at the side",
         motions=[rot("upperarm_{s}", FWD, 90)]),
    dict(key="arm_fwd", label="Forward", group="Arm {S}", sided=True, lo=-1.0,
         motions=[rot("upperarm_{s}", DOWN, 90)]),
    dict(key="arm_twist", label="Twist", group="Arm {S}", sided=True, lo=-1.0,
         motions=[kind("twist", "upperarm_{s}", 60)]),
    dict(key="elbow", label="Elbow bend", group="Arm {S}", sided=True,
         motions=[("hinge", "lowerarm_{s}", ("upperarm_{s}", "hand_{s}"), 130)]),
    # Hands
    dict(key="fist", label="Fist", group="Hand {S}", sided=True,
         motions=sum((finger(f) for f in FINGERS), []) + finger("thumb", THUMB_DEGS)),
    dict(key="thumb", label="Thumb", group="Hand {S}", sided=True, motions=finger("thumb", THUMB_DEGS)),
    dict(key="index", label="Index", group="Hand {S}", sided=True, motions=finger("index")),
    dict(key="middle", label="Middle", group="Hand {S}", sided=True, motions=finger("middle")),
    dict(key="ring", label="Ring", group="Hand {S}", sided=True, motions=finger("ring")),
    dict(key="pinky", label="Pinky", group="Hand {S}", sided=True, motions=finger("pinky")),
    dict(key="straight", label="Straighten", group="Hand {S}", sided=True,
         desc="1 = every finger perfectly straight (the rest pose is slightly curled)",
         motions=[kind("flat", f"{f}_0{i}_{{s}}", 1.0) for f in FINGERS for i in (1, 2, 3)]
         + [kind("flat", f"thumb_0{i}_{{s}}", 1.0) for i in (2, 3)]),
    dict(key="spread", label="Spread", group="Hand {S}", sided=True, lo=-0.5,
         motions=[kind("spread", "index_01_{s}", 12), kind("spread", "ring_01_{s}", -6),
                  kind("spread", "pinky_01_{s}", -14), kind("spread", "thumb_01_{s}", 15)]),
    dict(key="wrist_bend", label="Wrist bend", group="Hand {S}", sided=True, lo=-1.5,
         desc="1 = 60 deg toward the palm, -1.5 = 90 deg back",
         motions=[kind("curl", "hand_{s}", 60)]),
    dict(key="wrist_side", label="Wrist side", group="Hand {S}", sided=True, lo=-1.0,
         motions=[kind("spread", "hand_{s}", 30)]),
    dict(key="wrist_twist", label="Wrist twist", group="Hand {S}", sided=True, lo=-1.0,
         motions=[kind("twist", "lowerarm_{s}", 70)]),
    # Legs
    dict(key="leg_fwd", label="Forward", group="Leg {S}", sided=True, lo=-1.0,
         motions=[rot("thigh_{s}", IN, 90)]),
    dict(key="leg_out", label="Out", group="Leg {S}", sided=True, lo=-0.3,
         motions=[rot("thigh_{s}", FWD, 45)]),
    dict(key="leg_twist", label="Twist", group="Leg {S}", sided=True, lo=-1.0,
         motions=[kind("twist", "thigh_{s}", 40)]),
    dict(key="knee", label="Knee bend", group="Leg {S}", sided=True,
         motions=[rot("calf_{s}", OUT, 120)]),
    dict(key="foot_point", label="Foot point", group="Leg {S}", sided=True, lo=-1.0,
         motions=[rot("foot_{s}", OUT, 35)]),
    dict(key="toes", label="Toes", group="Leg {S}", sided=True, lo=-1.0,
         motions=[rot("ball_{s}", OUT, 30)]),
]

FACE_GROUPS = ["Eyes", "Brows", "Mouth", "Cheeks", "Expressions"]
BODY_GROUPS = ["Head", "Torso", "Arm L", "Arm R", "Hand L", "Hand R", "Leg L", "Leg R"]
GROUPS = FACE_GROUPS + BODY_GROUPS

# Sliders that switch a limb from its IK handle to FK as soon as one is not 0
LIMB_SWITCH = {
    "arm": ("arm_raise", "arm_fwd", "arm_twist", "elbow", "wrist_bend", "wrist_side", "wrist_twist"),
    "leg": ("leg_fwd", "leg_out", "leg_twist", "knee", "foot_point"),
}
# limb, side -> (upper, lower, end, pole direction)
LIMBS = {
    "arm": ("upperarm_{s}", "lowerarm_{s}", "hand_{s}", BACK),
    "leg": ("thigh_{s}", "calf_{s}", "foot_{s}", FWD),
}

# Faces (also built as 0-1 sliders in the Expressions group)
FACE_PRESETS = {
    "Smile": {"smile_l": 0.8, "smile_r": 0.8, "cheek_raise_l": 0.4, "cheek_raise_r": 0.4, "squint_l": 0.2, "squint_r": 0.2},
    "Laugh": {"smile_l": 1, "smile_r": 1, "jaw_open": 0.6, "cheek_raise_l": 0.7, "cheek_raise_r": 0.7,
              "squint_l": 0.5, "squint_r": 0.5, "brow_up_l": 0.3, "brow_up_r": 0.3},
    "Angry": {"brow_down_l": 1, "brow_down_r": 1, "sneer_l": 0.6, "sneer_r": 0.6, "frown_l": 0.5, "frown_r": 0.5,
              "squint_l": 0.4, "squint_r": 0.4},
    "Sad": {"brow_sad_l": 1, "brow_sad_r": 1, "frown_l": 0.8, "frown_r": 0.8, "look_ud": -0.3},
    "Surprised": {"brow_up_l": 1, "brow_up_r": 1, "wide_l": 1, "wide_r": 1, "jaw_open": 0.5},
    "Wink": {"blink_l": 1, "smile_l": 0.6, "smile_r": 0.4, "cheek_raise_l": 0.6},
    "Smirk": {"smile_l": 0.9, "brow_up_r": 0.4, "squint_l": 0.3},
    "Scared": {"brow_sad_l": 1, "brow_sad_r": 1, "brow_up_l": 0.5, "brow_up_r": 0.5, "wide_l": 1, "wide_r": 1,
               "jaw_open": 0.3, "frown_l": 0.5, "frown_r": 0.5},
    # soft pucker + slight head tilt/turn reads more natural than a full pucker
    "Kiss": {"blink_l": 1, "blink_r": 1, "pucker": 0.75, "squint_l": 0.2, "squint_r": 0.2,
             "brow_sad_l": 0.15, "brow_sad_r": 0.15, "head_tilt": 0.45, "head_nod": -0.2, "head_turn": 0.15},
}

# Body poses (FK sliders; body groups not listed go back to 0)
POSE_PRESETS = {
    "Arms down": {"arm_raise_l": -0.45, "arm_raise_r": -0.45, "elbow_l": 0.1, "elbow_r": 0.1},
    "T-pose": {"arm_raise_l": 0.45, "arm_raise_r": 0.45},
    "Wave": {"arm_raise_l": -0.45, "arm_raise_r": 1.0, "elbow_r": 0.75, "arm_fwd_r": 0.15,
             "wrist_bend_r": -0.2, "spread_r": 0.6, "head_tilt": -0.25},
    "Victory": {"arm_raise_l": 1.35, "arm_raise_r": 1.35, "elbow_l": 0.15, "elbow_r": 0.15,
                "fist_l": 1, "fist_r": 1, "head_nod": -0.3},
    "Point": {"arm_raise_l": -0.45, "arm_raise_r": 0.4, "arm_fwd_r": 0.9, "middle_r": 1, "ring_r": 1,
              "pinky_r": 1, "thumb_r": 0.7, "head_turn": -0.3},
    "Run": {"arm_raise_l": -0.35, "arm_raise_r": -0.35, "arm_fwd_l": 0.6, "elbow_l": 0.8, "arm_fwd_r": -0.4,
            "elbow_r": 0.7, "fist_l": 0.7, "fist_r": 0.7, "leg_fwd_r": 0.6, "knee_r": 0.7,
            "leg_fwd_l": -0.35, "knee_l": 0.6, "torso_bend": 0.3},
    "Sit": {"leg_fwd_l": 0.95, "leg_fwd_r": 0.95, "knee_l": 0.8, "knee_r": 0.8, "arm_raise_l": -0.4,
            "arm_raise_r": -0.4, "arm_fwd_l": 0.3, "arm_fwd_r": 0.3, "elbow_l": 0.4, "elbow_r": 0.4},
    "Thinking": {"arm_raise_l": -0.45, "arm_raise_r": -0.2, "arm_fwd_r": 0.6, "elbow_r": 1.0,
                 "fist_r": 0.6, "index_r": 0.2, "head_tilt": 0.2, "head_nod": -0.1},
}

# Gestures (face + body together; every other slider goes back to 0)
_BLOW_KISS_ARM = {"arm_raise_l": -0.45, "elbow_l": 0.1}
_BLOW_KISS_HAND = {"straight_r": 1, "spread_r": -0.3}   # flat hand, fingers straight and together
GESTURE_PRESETS = {
    # the Kiss face; open palm flat over the mouth, fingers across the face (kept below the nose)
    "Blow kiss 1 (lips)": {**_BLOW_KISS_ARM, **FACE_PRESETS["Kiss"], **_BLOW_KISS_HAND,
                           "arm_fwd_r": 0.89, "arm_raise_r": 0.55, "elbow_r": 0.63, "wrist_bend_r": 0.0,
                           "arm_twist_r": -0.74, "wrist_twist_r": -1.43},
    # same hand shape; wrist bent back 90 deg, upper arm swung about 50 deg outward from straight ahead
    "Blow kiss 2 (throw)": {**_BLOW_KISS_ARM, **_BLOW_KISS_HAND, "arm_fwd_r": 0.4, "arm_raise_r": 0.8, "elbow_r": 0.27,
                            "wrist_bend_r": -1.5, "arm_twist_r": -0.85, "wrist_twist_r": -0.08,
                            "blink_l": 1, "smile_l": 0.8, "smile_r": 0.6, "cheek_raise_l": 0.5, "pucker": 0.25,
                            "head_tilt": 0.25, "brow_up_r": 0.3},
}

README_TEXT = """Face Rig Sliders  使い方

==== 1. 準備 ====
キャラ（アーマチュアかメッシュ）を選んで、Nキー → Face Sliders タブ → Build sliders。
もう一度押すと作り直し、ゴミ箱ボタンで全部削除（元のボーンに戻る）。

==== 2. レンダー ====
Shelf タブの Camera。上の段で角度（Front / 3/4 / Side / Low）を選び、
Full body（全身）・Knee up（ひざ上）・Bust up（胸から上）・Face（顔）のボタンでカメラを合わせる。
Free camera を押すと今見ている画面がそのままカメラになり、Move camera with view がオンの間は
画面を回す・ズームするとカメラも一緒に動く。決まったらオフにする。F12 でレンダー。
サイズは 1080x1350（縦長）と 1920x1080（横長）から選ぶ。
Transparent にチェックを入れると、キャラクター（何人いても全員）以外を消して背景を透明にする（PNGで保存）。
チェックを外すと元に戻る。

==== 2b. スタジオ ====
Shelf タブの Studio。背景は Studio（撮影スタジオの曲面の壁、色を選べる）か
Burst（フォートナイト風の光る背景、レア度の色を選べる）。Lights でライトを Soft / Dramatic / Neon に切り替え。
カメラのボタンを押すと背景とライトも自動でカメラに合わせて動く。Free camera のあとは Fit to camera を押す。
Burst の光は EEVEE か Cycles で見える（Workbench では見えない）。
Hearts（ハート）・Roses（薔薇とキラキラ）・Diamonds（宝石）・Speed lines（集中線、Color が背景色）は
毎回ちがう配置で自動生成。Randomize で作り直し、
気に入った配置は Seed の数字を覚えておけば同じものを作り直せる。
Blur background にチェックを入れると、顔にピントを合わせて背景をぼかす。
レンダー画面では Home キーで全体表示、Esc で戻る。

==== 3. ポーズ ====
関節の色つきリング（左=青、右=赤、中央=黄）をクリックして R で回す。
R のあと X / Y / Z を押すと1つの軸だけで回る。
手の球と足の立方体（緑）は G で動かすと腕・脚が丸ごとついてくる（IK）。
Pose タブのスライダーで目・口・眉・手・指など全部動かせる。
腕や脚のスライダーを動かすと、その手足は FK に切り替わる。
その手足のスライダーを全部 0 に戻すと、また球・立方体のハンドルで動く。
Ctrl+Z で元に戻す。Alt+R で回転リセット、Alt+G で位置リセット。

==== 4. 表情とポーズ ====
Shelf タブ。Faces のボタンで表情、Poses のボタンで体のポーズ。
Gestures のボタンは顔と体をまとめて動かす（投げチュー 1・2 など）。
Faces の Neutral で顔だけリセット、Poses の Rest で体だけリセット。
Save current で今のスライダーを名前をつけて保存（このファイルに保存される）。

==== 5. 物理 ====
Pose タブ下の Game physics。Live physics をオンにすると髪・布などの揺れボーン（dyn_）が動く。
Settle を押すと、今のポーズで揺れが落ち着いた形にする（レンダー前に押す）。
"""


# Slider expansion (sided keys, mirrored bones/vectors)

def mirror_vec(k, v):
    x, y, z = v
    # rotation axes are pseudovectors, so mirroring flips the other two components
    return (x, -y, -z) if k == "rot" else (-x, y, z)


def side_name(name, side):
    return name.replace("{S}", side).replace("{s}", side.lower())


def expand_motion(m, side, mirrored):
    k, bone, vec, amount = m
    if k == "hinge":
        return (k, side_name(bone, side), tuple(side_name(b, side) for b in vec), amount)
    if mirrored and vec is not None:
        vec = mirror_vec(k, vec)
    return (k, side_name(bone, side), vec, amount)


def base_sliders():
    """Yields (key, label, group, lo, hi, desc, motions) with concrete bone names."""
    for s in SLIDERS:
        lo, hi, desc = s.get("lo", 0.0), s.get("hi", 1.0), s.get("desc", "")
        if s.get("sided"):
            for side in ("L", "R"):
                motions = [expand_motion(m, side, side == "R") for m in s["motions"]]
                per_side_group = "{S}" in s["group"]
                group = s["group"].replace("{S}", side)
                label = s["label"] if per_side_group else f"{s['label']} {side}"
                yield f"{s['key']}_{side.lower()}", label, group, lo, hi, desc, motions
        else:
            motions = []
            for m in s["motions"]:
                if "{S}" in m[1] or "{s}" in m[1]:
                    motions.append(expand_motion(m, "L", False))
                    motions.append(expand_motion(m, "R", True))
                else:
                    motions.append(m)
            yield s["key"], s["label"], s["group"], lo, hi, desc, motions


def all_slider_info():
    """(key, label, group, lo, hi, desc) for every slider, including the Expressions group."""
    out = [row[:6] for row in base_sliders()]
    out += [(expr_key(n), n, "Expressions", 0.0, 1.0, f"Blend in the {n} face") for n in FACE_PRESETS]
    return out


def expr_key(name):
    return "expr_" + name.lower()


# Geometry helpers (bone directions, palm normal)

CHAIN_NEXT = {"pelvis": "spine_01", "spine_01": "spine_02", "spine_02": "spine_03", "spine_03": "spine_04",
              "spine_04": "spine_05", "spine_05": "neck_01", "neck_01": "neck_02", "neck_02": "head"}
SIDE_NEXT = {"clavicle": "upperarm", "upperarm": "lowerarm", "lowerarm": "hand", "hand": "middle_metacarpal",
             "thigh": "calf", "calf": "foot", "foot": "ball"}


def chain_next(name):
    if name in CHAIN_NEXT:
        return CHAIN_NEXT[name]
    base, _, side = name.rpartition("_")
    if base in SIDE_NEXT:
        return f"{SIDE_NEXT[base]}_{side}"
    if base.endswith(("_01", "_02")):
        return f"{base[:-1]}{int(base[-1]) + 1}_{side}"
    if base.endswith("_metacarpal"):
        return f"{base[:-len('_metacarpal')]}_01_{side}"
    return None


def chain_dir(bones, name):
    bone = bones[name]
    nxt = chain_next(name)
    if nxt and nxt in bones:
        return (bones[nxt].head_local - bone.head_local).normalized()
    if bone.parent:
        d = bone.head_local - bone.parent.head_local
        if d.length > 1e-6:
            return d.normalized()
    return Vector((0, 0, 1))


def palm_normal(bones, side):
    """Unit vector from the palm outward (the side the fingers curl toward)."""
    need = [f"{n}_{side}" for n in ("hand", "index_01", "pinky_01", "middle_01")]
    if not all(n in bones for n in need):
        return None
    hand, index, pinky, middle = (bones[n].head_local for n in need)
    n = (index - pinky).cross(middle - hand).normalized()
    # the cross product of mirrored vectors flips sign, so each side needs its own sign
    return -n if side == "l" else n


def head_scale(bones):
    for left, right in (("FACIAL_L_Eye", "FACIAL_R_Eye"), ("L_eye", "R_eye")):   # new or older face rig
        if left in bones and right in bones:
            d = (bones[left].head_local - bones[right].head_local).length
            if d > 1e-5:
                return d / REF_EYE_DIST
    return 1.0


def nearest_local_axis(bone, axis):
    """Index and sign of the bone-local rotation channel closest to an armature-space axis."""
    local = bone.matrix_local.to_3x3().inverted() @ Vector(axis).normalized()
    idx = max(range(3), key=lambda i: abs(local[i]))
    return idx, (1.0 if local[idx] >= 0 else -1.0)


def motion_axis(bones, k, name, vec):
    """Armature-space rotation axis for one motion, or None if it can't be computed."""
    if k == "rot":
        return Vector(vec)
    if k == "hinge":
        parent, child = vec
        if parent not in bones or child not in bones:
            return None
        axis = (bones[name].head_local - bones[parent].head_local).cross(bones[child].head_local - bones[name].head_local)
        return axis.normalized() if axis.length > 1e-6 else None
    side = name.rpartition("_")[2]
    # twist/spread axes are plain directions; flip them on the right so + moves both sides as mirror images
    flip = -1.0 if side == "r" else 1.0
    if k == "twist":
        return chain_dir(bones, name) * flip
    palm = palm_normal(bones, side)
    if palm is None:
        return None
    if k == "spread":
        return palm * flip
    axis = chain_dir(bones, name).cross(palm)            # "curl": turns the bone toward the palm
    return axis.normalized() if axis.length > 1e-6 else None


def rest_bend(bones, name):
    """Degrees a finger joint is already curled toward the palm in the rest pose."""
    bone = bones[name]
    if not bone.parent:
        return 0.0
    nxt = chain_next(name)
    if not nxt or nxt not in bones:
        # fingertip: no child to measure, so assume it follows the middle joint
        return rest_bend(bones, bone.parent.name) * 0.8 if bone.parent.name.startswith(name[:-5]) else 0.0
    seg_in = bone.head_local - bone.parent.head_local
    seg_out = bones[nxt].head_local - bone.head_local
    axis = motion_axis(bones, "curl", name, None)
    if axis is None or seg_in.length < 1e-6 or seg_out.length < 1e-6:
        return 0.0
    sign = 1.0 if axis.dot(seg_in.cross(seg_out)) > 0 else -1.0
    return math.degrees(seg_in.angle(seg_out)) * sign


# Older Fortnite heads use a ~20-bone face rig (L_eye, L_eye_lid_upper_mid, L_lip_corner, C_jaw, L_brow_mid...)
# instead of the FACIAL_* rig. Each FACIAL_* bone the sliders use maps to its nearest old bone:
# FACIAL name ("{S}" part after the side, or the full name for centre bones) -> (old bone, pivot bone, strength).
# A pivot means "turn around that bone" (the old eyelid bones sit on the lid, not in the eyeball centre).
OLD_FACE = {
    "Eye": ("{S}_eye", None, 1.0),
    "EyelidUpperA": ("{S}_eye_lid_upper_mid", "{S}_eye", 1.0),
    "EyelidLowerA": ("{S}_eye_lid_lower_mid", "{S}_eye", 1.0),
    "ForeheadIn": ("C_brow_mid", None, 0.5),          # one middle brow bone shared by both sides
    "ForeheadMid": ("{S}_brow_mid", None, 1.0),
    "ForeheadOut": ("{S}_brow_outer", None, 1.0),
    "CheekOuter": ("{S}_cheek_inner", None, 1.0),     # one cheek bone per side stands in for all cheek bones
    "CheekInner": ("{S}_cheek_inner", None, 1.0),
    "CheekLower": ("{S}_cheek_inner", None, 1.0),
    "NasolabialBulge": ("{S}_cheek_inner", None, 1.0),
    "LipCorner": ("{S}_lip_corner", None, 1.0),
    "LipUpperOuter": ("{S}_lip_upper_outer", None, 1.0),
    "LipLowerOuter": ("{S}_lip_lower_outer", None, 1.0),
    "LipUpper": ("{S}_lip_upper_outer", None, 1.0),
    "LipLower": ("{S}_lip_lower_outer", None, 1.0),
    "FACIAL_C_Jaw": ("C_jaw", None, 1.0),             # the old jaw carries the lower lips itself
    "FACIAL_C_LipUpper": ("C_lip_upper_mid", None, 1.0),
    "FACIAL_C_LipLower": ("C_lip_lower_mid", None, 1.0),
    "FACIAL_C_MouthUpper": ("C_lip_upper_mid", None, 1.0),
    "FACIAL_C_MouthLower": ("C_lip_lower_mid", None, 1.0),
}


def old_face_bone(bones, name):
    """(old-rig bone, pivot or None, strength) standing in for a missing FACIAL_* bone, or None."""
    if not name.startswith("FACIAL_") or len(name) < 10:
        return None
    side = name[7]
    hit = OLD_FACE.get(name if side == "C" else name[9:])
    if hit is None:
        return None
    old, pivot, factor = hit
    old = old.replace("{S}", side)
    pivot = pivot.replace("{S}", side) if pivot else None
    return (old, pivot, factor) if old in bones and (pivot is None or pivot in bones) else None


def channel_terms(bones, motions, scale):
    """[(bone, data_path, index, coef)] for one slider; motions on missing bones are skipped."""
    terms = []
    plan = []   # (kind, bone, vec, amount, pivot)
    remapped = {}
    for k, name, vec, amount in motions:
        alt = old_face_bone(bones, name) if name not in bones else None
        if alt is None:
            plan.append((k, name, vec, amount, None))
            continue
        old, pivot, factor = alt
        # several FACIAL bones can land on one old bone: keep only the strongest motion of each kind
        key = (k, old)
        if key not in remapped or abs(amount * factor) > abs(remapped[key][3]):
            remapped[key] = (k, old, vec, amount * factor, pivot)
    plan += remapped.values()
    for k, name, vec, amount, pivot in plan:
        if name not in bones:
            continue
        bone = bones[name]
        if k == "flat":   # undo the rest-pose curl exactly (slider 1 = straight)
            k, amount = "curl", -rest_bend(bones, name) * amount
        if k == "loc":
            local = bone.matrix_local.to_3x3().inverted() @ (Vector(vec).normalized() * amount * scale)
            terms += [(name, "location", i, local[i]) for i in range(3) if abs(local[i]) > 1e-7]
            continue
        axis = motion_axis(bones, k, name, vec)
        if axis is None:
            continue
        idx, sign = nearest_local_axis(bone, axis)
        terms.append((name, "rotation_euler", idx, sign * math.radians(amount)))
        if pivot:   # turning around the pivot = own turn + the head sliding along the arc (straight line is close enough)
            arm_offset = bone.head_local - bones[pivot].head_local
            slide = Matrix.Rotation(math.radians(amount), 3, axis) @ arm_offset - arm_offset
            local = bone.matrix_local.to_3x3().inverted() @ slide
            terms += [(name, "location", i, local[i]) for i in range(3) if abs(local[i]) > 1e-7]
    return terms


# Armature lookup / mode helpers

def find_armature(context):
    ob = context.active_object
    if ob is None:
        return None
    if ob.type == "ARMATURE":
        return ob
    if ob.type == "MESH":
        return ob.find_armature() or (ob.parent if ob.parent and ob.parent.type == "ARMATURE" else None)
    return None


def is_built(arm):
    return arm is not None and META_KEY in arm.keys()


def get_meta(arm):
    return json.loads(arm[META_KEY]) if META_KEY in arm.keys() else {}


def set_mode(arm, mode):
    ctx = bpy.context
    if ctx.view_layer.objects.active is not arm:
        if ctx.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        ctx.view_layer.objects.active = arm
    arm.select_set(True)
    if arm.mode != mode:
        bpy.ops.object.mode_set(mode=mode)


# Drivers

def add_driver(owner, path, idx, inputs, expression):
    """inputs: [(var_name, armature, prop_key)]. Only plain arithmetic/abs/min/max, so no script auto-exec needed."""
    fc = owner.driver_add(path, idx) if idx is not None else owner.driver_add(path)
    drv = fc.driver
    drv.type = "SCRIPTED"
    for var in list(drv.variables):
        drv.variables.remove(var)
    for name, arm, prop in inputs:
        var = drv.variables.new()
        var.name = name
        var.type = "SINGLE_PROP"
        var.targets[0].id_type = "OBJECT"
        var.targets[0].id = arm
        var.targets[0].data_path = f'["{prop}"]'
    drv.expression = expression
    for mod in list(fc.modifiers):
        fc.modifiers.remove(mod)
    return fc


# When one bone turns around several axes, the order matters. This is the order the poses were tuned with
# (lower = applied first); sliders not listed come last.
ROTATION_ORDER = {
    "arm_twist": 0, "arm_fwd": 1, "arm_raise": 2,
    "wrist_twist": 0, "elbow": 1,
    "head_turn": 0, "head_nod": 1, "head_tilt": 2,
    "torso_twist": 0, "torso_bend": 1, "torso_side": 2,
    "leg_twist": 0, "leg_fwd": 1, "leg_out": 2,
    "look_ud": 0, "look_lr": 1,
}


def build_slider_drivers(arm, made, modes):
    bones = arm.data.bones
    scale = head_scale(bones)
    per_key = {}
    for key, label, group, lo, hi, desc, motions in base_sliders():
        terms = channel_terms(bones, motions, scale)
        if terms:
            per_key[key] = (label, group, lo, hi, desc, terms)

    def new_prop(key, label, lo, hi, desc):
        prop = PREFIX + key
        arm[prop] = 0.0
        arm.id_properties_ui(prop).update(min=lo, max=hi, soft_min=lo, soft_max=hi, default=0.0, description=desc or label)
        made.append(key)
        return prop

    for key, (label, group, lo, hi, desc, terms) in per_key.items():
        new_prop(key, label, lo, hi, desc)
    # Expressions sliders feed the basic sliders they are made of, not the bones directly: a bone formula listing
    # every Expressions slider would pass Blender's 255-character limit for driver expressions and stop working.
    feeds = {}   # basic slider -> [(expression slider prop, weight)]
    for name, values in FACE_PRESETS.items():
        parts = [(comp, w) for comp, w in values.items() if comp in per_key]
        if parts:
            prop = new_prop(expr_key(name), name, 0.0, 1.0, f"Blend in the {name} face")
            for comp, w in parts:
                feeds.setdefault(comp, []).append((prop, w))
    source = {}   # basic slider -> the property the bone drivers read
    for key in per_key:
        source[key] = PREFIX + key
        if key in feeds:
            eff = f"{PREFIX}_eff_{key}"   # hidden: slider value + its share of every Expressions slider
            arm[eff] = 0.0
            inputs = [("v", arm, PREFIX + key)] + [(f"e{n}", arm, p) for n, (p, _) in enumerate(feeds[key])]
            add_driver(arm, f'["{eff}"]', None, inputs,
                       "v + " + " + ".join(f"e{n}*{w:.4g}" for n, (_, w) in enumerate(feeds[key])))
            source[key] = eff

    channels = {}
    turn_order = {}   # (bone, axis index) -> how early that turn is applied (see ROTATION_ORDER)
    for key, (label, group, lo, hi, desc, terms) in per_key.items():
        base = key[:-2] if key.endswith(("_l", "_r")) else key
        for bone, path, idx, coef in terms:
            channels.setdefault((bone, path, idx), []).append((source[key], coef))
            if path == "rotation_euler":
                prio = ROTATION_ORDER.get(base, 9)
                turn_order[(bone, idx)] = min(prio, turn_order.get((bone, idx), 9))

    for (bone, path, idx), contribs in channels.items():
        pb = arm.pose.bones[bone]
        modes.setdefault(bone, pb.rotation_mode)
        if path == "rotation_euler":
            # apply the turns in a fixed physical order (twist, then swing...), whatever axis letters the importer
            # gave this bone; FortniteRenders and FortnitePorting roll many bones 90 deg differently
            order = sorted(range(3), key=lambda i: (turn_order.get((bone, i), 9), i))
            pb.rotation_mode = "".join("XYZ"[i] for i in order)
        inputs = [(f"v{n}", arm, prop) for n, (prop, _) in enumerate(contribs)]
        expr = " + ".join(f"v{n}*{coef:.6g}" for n, (_, coef) in enumerate(contribs))
        if len(expr) > 250:   # Blender cuts driver expressions at 255 characters
            expr = " + ".join(f"v{n}*{coef:.3g}" for n, (_, coef) in enumerate(contribs))
        add_driver(pb, path, idx, inputs, expr)


# Widgets (custom bone shapes)

def widget_collection(scene):
    coll = bpy.data.collections.get(WGT_COLL)
    if coll is None:
        coll = bpy.data.collections.new(WGT_COLL)
    if coll.name not in scene.collection.children:
        scene.collection.children.link(coll)
    for vl in scene.view_layers:
        lc = vl.layer_collection.children.get(coll.name)
        if lc:
            lc.exclude = True
    return coll


def circle(n, plane, r=1.0):
    pts = []
    for i in range(n):
        a = 2 * math.pi * i / n
        c, s = math.cos(a) * r, math.sin(a) * r
        pts.append({"XZ": (c, 0, s), "XY": (c, s, 0), "YZ": (0, c, s)}[plane])
    return pts


def make_widget(coll, name, verts, edges):
    ob = bpy.data.objects.get(name)
    if ob:
        return ob
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, edges, [])
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    return ob


def loop_edges(start, n):
    return [(start + i, start + (i + 1) % n) for i in range(n)]


def build_widgets(scene):
    coll = widget_collection(scene)
    ring = make_widget(coll, "WGT_fs_ring", circle(32, "XZ"), loop_edges(0, 32))
    sv = circle(24, "XY") + circle(24, "XZ") + circle(24, "YZ")
    sphere = make_widget(coll, "WGT_fs_sphere", sv, loop_edges(0, 24) + loop_edges(24, 24) + loop_edges(48, 24))
    cv = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    ce = [(a, b) for a in range(8) for b in range(a + 1, 8) if sum(cv[a][i] != cv[b][i] for i in range(3)) == 1]
    cube = make_widget(coll, "WGT_fs_cube", cv, ce)
    dv = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    de = [(a, b) for a in range(6) for b in range(a + 1, 6) if a // 2 != b // 2]
    diamond = make_widget(coll, "WGT_fs_diamond", dv, de)
    return {"ring": ring, "sphere": sphere, "cube": cube, "diamond": diamond}


# Control rig: rings on joints, IK handles, FK/IK switch

RING_SIZES = {"root": 0.35, "pelvis": 0.17, "spine": 0.15, "neck": 0.07, "head": 0.12, "clavicle": 0.06,
              "upperarm": 0.065, "lowerarm": 0.055, "hand": 0.05, "thumb": 0.016, "finger": 0.013,
              "thigh": 0.1, "calf": 0.08, "foot": 0.065, "ball": 0.045}


def control_bones(bones):
    names = ["root", "pelvis"] + [f"spine_0{i}" for i in range(1, 6)] + ["neck_01", "neck_02", "head"]
    for s in ("l", "r"):
        names += [f"{b}_{s}" for b in ("clavicle", "upperarm", "lowerarm", "hand", "thigh", "calf", "foot", "ball")]
        names += [f"{f}_0{i}_{s}" for f in ("thumb",) + FINGERS for i in (1, 2, 3)]
    return [n for n in names if n in bones]


def ring_size(name):
    base = name.rpartition("_")[0] if name.endswith(("_l", "_r")) else name
    if base.startswith("thumb"):
        return RING_SIZES["thumb"]
    if base.startswith(FINGERS):
        return RING_SIZES["finger"]
    for k, v in RING_SIZES.items():
        if base.startswith(k):
            return v
    return 0.05


def side_palette(name):
    if name.endswith("_l"):
        return "THEME04"   # blue
    if name.endswith("_r"):
        return "THEME01"   # red
    return "THEME09"       # yellow


def set_shape(pb, shape, size, direction, palette):
    pb.custom_shape = shape
    pb.use_custom_shape_bone_size = False
    pb.custom_shape_scale_xyz = (size, size, size)
    local = pb.bone.matrix_local.to_3x3().inverted() @ direction
    pb.custom_shape_rotation_euler = Vector((0, 1, 0)).rotation_difference(local).to_euler()
    pb.custom_shape_wire_width = 2.0
    pb.color.palette = palette


def build_ik_bones(arm):
    """Edit-mode part: MCH chain, follow bones, hand/foot handles and pole targets. Returns created limbs."""
    eb = arm.data.edit_bones
    limbs = []
    for limb, (u, l, e, pole_dir) in LIMBS.items():
        for s in ("l", "r"):
            upper, lower, end = (n.replace("{s}", s) for n in (u, l, e))
            if not all(n in eb for n in (upper, lower, end)):
                continue
            mirrored = pole_dir if s == "l" else (pole_dir[0] * -1, pole_dir[1], pole_dir[2])
            parent = eb[upper].parent
            root = eb.get("root")

            mch_u = eb.new(f"MCH_ik_{upper}")
            mch_u.head, mch_u.tail, mch_u.parent = eb[upper].head, eb[lower].head, parent
            mch_l = eb.new(f"MCH_ik_{lower}")
            mch_l.head, mch_l.tail, mch_l.parent = eb[lower].head, eb[end].head, mch_u
            mch_l.use_connect = True
            # follow bones copy the real bones' rest orientation, so Copy Transforms is exact at rest
            for src, par in ((upper, mch_u), (lower, mch_l)):
                fb = eb.new(f"FS_follow_{src}")
                fb.head, fb.tail, fb.roll, fb.parent = eb[src].head, eb[src].tail, eb[src].roll, par
            handle = eb.new(f"IK_{limb}_{s}")
            handle.head, handle.tail, handle.roll, handle.parent = eb[end].head, eb[end].tail, eb[end].roll, root
            pole = eb.new(f"IK_pole_{limb}_{s}")
            dist = (eb[upper].head - eb[lower].head).length * 1.2
            pole.head = eb[lower].head + Vector(mirrored) * dist
            pole.tail = pole.head + Vector((0, 0, 0.05))
            pole.parent = root
            limbs.append((limb, s, upper, lower, end))
    for b in eb:
        if b.name.startswith(CREATED_PREFIXES):
            b.use_deform = False
    return limbs


def solve_pole_angle(arm, upper, lower):
    """Pole angle that keeps the IK chain in its rest pose (brute force, coarse then fine)."""
    con = arm.pose.bones[f"MCH_ik_{lower}"].constraints["FS_IK"]
    pb = arm.pose.bones[f"MCH_ik_{upper}"]
    rest = arm.data.bones[pb.name].matrix_local.to_quaternion()

    def err(deg):
        con.pole_angle = math.radians(deg)
        bpy.context.view_layer.update()
        return rest.rotation_difference(pb.matrix.to_quaternion()).angle

    best = min((err(a), a) for a in range(-180, 180, 10))[1]
    best = min((err(a), a) for a in range(best - 10, best + 11))[1]
    con.pole_angle = math.radians(best)


def build_controls(arm, made, meta):
    scene = bpy.context.scene
    data = arm.data
    meta["coll_visible"] = {c.name: c.is_visible for c in data.collections_all}

    set_mode(arm, "EDIT")
    limbs = build_ik_bones(arm)
    set_mode(arm, "POSE")

    ctrl = data.collections.get(CTRL_COLL) or data.collections.new(CTRL_COLL)
    mch = data.collections.get(MCH_COLL) or data.collections.new(MCH_COLL)
    for c in data.collections_all:
        c.is_visible = c.name == CTRL_COLL
    bones = data.bones
    widgets = build_widgets(scene)

    # rings on joints
    for name in control_bones(bones):
        ctrl.assign(bones[name])
        direction = Vector((0, 0, 1)) if name == "root" else chain_dir(bones, name)
        set_shape(arm.pose.bones[name], widgets["ring"], ring_size(name), direction, side_palette(name))

    # IK constraints and handles
    for limb, s, upper, lower, end in limbs:
        for n in (f"MCH_ik_{upper}", f"MCH_ik_{lower}", f"FS_follow_{upper}", f"FS_follow_{lower}"):
            mch.assign(bones[n])
            ctrl.unassign(bones[n])
        handle, pole = f"IK_{limb}_{s}", f"IK_pole_{limb}_{s}"
        for n in (handle, pole):
            ctrl.assign(bones[n])
        shape = widgets["sphere"] if limb == "arm" else widgets["cube"]
        set_shape(arm.pose.bones[handle], shape, 0.06 if limb == "arm" else 0.07, Vector((0, 0, 1)), "THEME03")
        set_shape(arm.pose.bones[pole], widgets["diamond"], 0.025, Vector((0, 0, 1)), "THEME03")

        ik = arm.pose.bones[f"MCH_ik_{lower}"].constraints.new("IK")
        ik.name = "FS_IK"
        ik.target, ik.subtarget = arm, handle
        ik.pole_target, ik.pole_subtarget = arm, pole
        ik.chain_count = 2
        copies = []
        for real in (upper, lower):
            c = arm.pose.bones[real].constraints.new("COPY_TRANSFORMS")
            c.target, c.subtarget = arm, f"FS_follow_{real}"
            copies.append(c)
        c = arm.pose.bones[end].constraints.new("COPY_ROTATION")
        c.target, c.subtarget = arm, handle
        copies.append(c)
        for c in copies:
            c.name = "FS_IK_COPY"
        solve_pole_angle(arm, upper, lower)

        # IK while every FK slider of this limb is 0 and Force FK is off
        fk_prop = f"{PREFIX}fk_{limb}_{s}"
        arm[fk_prop] = False
        keys = [f"{PREFIX}{k}_{s}" for k in LIMB_SWITCH[limb] if f"{k}_{s}" in made]
        inputs = [(f"v{i}", arm, k) for i, k in enumerate(keys)] + [("f", arm, fk_prop)]
        total = " + ".join(f"abs(v{i})" for i in range(len(keys))) or "0"
        for c in copies:
            add_driver(c, "influence", None, inputs, f"max(0, 1 - ({total})*1000) * (1 - f)")
    arm.show_in_front = True
    meta["limbs"] = [[limb, s] for limb, s, *_ in limbs]


def remove_controls(arm, meta):
    data = arm.data
    for pb in arm.pose.bones:
        for c in [c for c in pb.constraints if c.name.startswith("FS_")]:
            pb.constraints.remove(c)
        if pb.custom_shape and pb.custom_shape.name.startswith("WGT_fs_"):
            pb.custom_shape = None
            pb.color.palette = "DEFAULT"
    if any(b.name.startswith(CREATED_PREFIXES) for b in data.bones):
        set_mode(arm, "EDIT")
        for b in [b for b in data.edit_bones if b.name.startswith(CREATED_PREFIXES)]:
            data.edit_bones.remove(b)
        set_mode(arm, "POSE")
    for name in (CTRL_COLL, MCH_COLL):
        c = data.collections.get(name)
        if c:
            data.collections.remove(c)
    for c in data.collections_all:
        c.is_visible = meta.get("coll_visible", {}).get(c.name, True)


# Build / remove the whole rig

def build_rig(arm):
    if is_built(arm):
        remove_rig(arm)
    made, modes, meta = [], {}, {"version": RIG_VERSION}
    build_slider_drivers(arm, made, modes)
    if not made:
        return 0
    build_controls(arm, made, meta)
    meta.update(sliders=made, modes=modes)
    arm[META_KEY] = json.dumps(meta)
    ensure_readme()
    PHYS_STATE.pop(arm.name, None)
    return len(made)


def rig_version(arm):
    return get_meta(arm).get("version", 1)


def upgrade_rig(arm):
    """Rebuilds a rig made by an older add-on version, keeping the slider values and saved presets."""
    values, live = current_values(arm), arm.fs_live_physics
    n = build_rig(arm)
    set_values(arm, values)
    arm.fs_live_physics = live
    return n


def upgrade_outdated():
    """Timer run shortly after a file opens: rebuilds every outdated rig in it."""
    ctx = bpy.context
    outdated = [o for o in bpy.data.objects if o.type == "ARMATURE" and is_built(o) and rig_version(o) < RIG_VERSION]
    if not outdated or not ctx.window_manager.windows:
        return None
    with ctx.temp_override(window=ctx.window_manager.windows[0]):
        prev = ctx.view_layer.objects.active
        prev_mode = prev.mode if prev else "OBJECT"
        for arm in outdated:
            try:
                upgrade_rig(arm)
                print(f"[Face Rig Sliders] {arm.name}: rig rebuilt for v{RIG_VERSION}")
            except RuntimeError as err:   # e.g. armature hidden; the panel then shows an Update button
                print(f"[Face Rig Sliders] {arm.name}: could not rebuild automatically ({err})")
        if ctx.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        if prev:
            ctx.view_layer.objects.active = prev
            if prev_mode != "OBJECT":
                bpy.ops.object.mode_set(mode=prev_mode)
    return None


@persistent
def on_file_loaded(_):
    bpy.app.timers.register(upgrade_outdated, first_interval=0.3)


def remove_rig(arm):
    meta = get_meta(arm)
    arm.fs_live_physics = False
    PHYS_STATE.pop(arm.name, None)
    if arm.animation_data:
        for fc in list(arm.animation_data.drivers):
            if any(PREFIX in t.data_path for v in fc.driver.variables for t in v.targets):
                arm.animation_data.drivers.remove(fc)
    remove_controls(arm, meta)
    for pb in arm.pose.bones:
        if pb.name in meta.get("modes", {}) or pb.name.startswith("dyn_"):
            pb.location = (0, 0, 0)
            pb.rotation_euler = (0, 0, 0)
            pb.rotation_quaternion = (1, 0, 0, 0)
            pb.rotation_mode = meta.get("modes", {}).get(pb.name, pb.rotation_mode)
    for k in [k for k in arm.keys() if k.startswith(PREFIX) and k != PRESET_KEY]:
        del arm[k]


# Values and presets

def set_values(arm, values, groups=None):
    """Sets sliders from a dict; sliders in `groups` that are not in the dict go back to 0."""
    for key, label, group, *_ in all_slider_info():
        prop = PREFIX + key
        if prop not in arm.keys():
            continue
        if key in values:
            arm[prop] = float(values[key])
        elif groups is None or group in groups:
            arm[prop] = 0.0
    arm.update_tag()
    screen = bpy.context.screen
    for area in screen.areas if screen else []:
        area.tag_redraw()


def current_values(arm):
    return {k: round(float(arm[PREFIX + k]), 4) for k, *_ in all_slider_info()
            if PREFIX + k in arm.keys() and abs(arm[PREFIX + k]) > 1e-4}


def user_presets(arm):
    return json.loads(arm[PRESET_KEY]) if PRESET_KEY in arm.keys() else {}


# Jiggle physics for dyn_* bones (spring toward the animated pose + gravity relative to the rest pose)

PHYS_STATE = {}   # armature name -> {bone: [pos, prev_pos]}
MAX_SWING = math.radians(60)


def dyn_bones(arm):
    bones = [b for b in arm.data.bones if b.name.startswith("dyn_")]
    return sorted(bones, key=lambda b: len(b.parent_recursive))


def dyn_tip(bone):
    """Rest-pose point (armature space) the bone swings: its first child's head, or the chain continued."""
    if bone.children:
        return bone.children[0].head_local
    d = bone.head_local - bone.parent.head_local if bone.parent else Vector((0, 0, -0.05))
    if d.length < 1e-6:
        d = Vector((0, 0, -0.05))
    return bone.head_local + d.normalized() * max(d.length, 0.03)


def physics_step(arm, steps=1, write=True):
    pose = arm.pose.bones
    stiffness, damping, gravity = arm.fs_phys_stiffness, arm.fs_phys_damping, arm.fs_phys_gravity
    down = (arm.matrix_world.inverted().to_3x3() @ Vector((0, 0, -1))).normalized()
    state = PHYS_STATE.setdefault(arm.name, {})
    bones = dyn_bones(arm)
    moved = 0.0
    for _ in range(steps):
        new_mats = {}
        for bone in bones:
            parent = bone.parent
            pm = new_mats.get(parent.name) if parent else None
            if parent and pm is None:
                pm = pose[parent.name].matrix
            rest_rel = parent.matrix_local.inverted() @ bone.matrix_local if parent else bone.matrix_local
            unrot = pm @ rest_rel if parent else bone.matrix_local
            head = unrot.translation
            tip_local = bone.matrix_local.inverted() @ dyn_tip(bone)
            target = unrot @ tip_local
            length = (target - head).length
            if length < 1e-6:
                new_mats[bone.name] = unrot
                continue
            frame = unrot.to_3x3() @ bone.matrix_local.to_3x3().inverted()
            pull = (down - frame @ down) * gravity * length
            p, prev = state.get(bone.name, (target.copy(), target.copy()))
            vel = (p - prev) * damping
            nxt = p + vel + (target - p) * stiffness + pull
            nxt = head + (nxt - head).normalized() * length
            moved = max(moved, (nxt - p).length)
            state[bone.name] = (nxt, p)
            q = (target - head).normalized().rotation_difference((nxt - head).normalized())
            if q.angle > MAX_SWING:   # keep chains from folding over themselves
                q = Quaternion(q.axis, MAX_SWING)
                nxt = head + q @ (target - head)
                state[bone.name] = (nxt, p)
            rot3 = q.to_matrix() @ unrot.to_3x3()
            new = rot3.to_4x4()
            new.translation = head
            new_mats[bone.name] = new
            if write:
                pb = pose[bone.name]
                pb.rotation_mode = "QUATERNION"
                pb.rotation_quaternion = (unrot.inverted() @ new).to_quaternion()
    return moved


def physics_timer():
    try:
        objs = [o for o in bpy.data.objects if o.type == "ARMATURE" and o.get(META_KEY) and o.fs_live_physics]
    except (AttributeError, ReferenceError):
        return 0.5
    if not objs or (bpy.context.mode or "").startswith("EDIT"):
        return 0.25
    for arm in objs:
        physics_step(arm, 2)
    return 1 / 30


def on_live_toggle(self, context):
    PHYS_STATE.pop(self.name, None)


# Camera, lights and README

def ensure_readme():
    txt = bpy.data.texts.get(README_NAME) or bpy.data.texts.new(README_NAME)
    txt.clear()
    txt.write(README_TEXT)
    return txt


# shot -> (label, lens mm, lower edge of the frame, margin)
CAMERA_SHOTS = {
    "FULL": ("Full body", 50, "feet", 1.10),
    "KNEE": ("Knee up", 50, "knee", 1.08),
    "BUST": ("Bust up", 85, "chest", 1.12),
    "FACE": ("Face", 105, "chin", 1.22),
}
# angle -> (label, degrees around the character toward its own left, camera below eye line)
CAMERA_ANGLES = {
    "FRONT": ("Front", 0, False),
    "THREE_Q": ("3/4", 35, False),
    "SIDE": ("Side", 90, False),
    "LOW": ("Low", 20, True),
}


# size -> (label, width, height)
CAMERA_SIZES = {
    "PORTRAIT": ("1080x1350", 1080, 1350),
    "WIDE": ("1920x1080", 1920, 1080),
}


def on_cam_size(scene, context):
    """Re-frames the last camera shot for the new size (or just sets the resolution)."""
    last = json.loads(scene.get("fs_cam_last", "{}"))
    arm = bpy.data.objects.get(last.get("arm", ""))
    if arm is not None and is_built(arm) and scene.camera and scene.camera.name == "FS Render Camera":
        add_render_camera(context, arm, last.get("shot", "FULL"), scene.fs_cam_angle)
    else:
        scene.render.resolution_x, scene.render.resolution_y = CAMERA_SIZES[scene.fs_cam_size][1:]


# Transparent background: everything that is not part of a character is hidden from the render

RENDER_TYPES = {"MESH", "CURVE", "SURFACE", "META", "FONT", "VOLUME", "GPENCIL", "GREASEPENCIL", "POINTCLOUD", "CURVES", "EMPTY"}


def character_objects(scene):
    """Every object that belongs to a character: rigged armatures, their meshes, children and attachments."""
    rigs = set()
    for o in scene.objects:
        if o.type == "MESH":
            for m in o.modifiers:
                if m.type == "ARMATURE" and m.object:
                    rigs.add(m.object)
            if o.parent and o.parent.type == "ARMATURE":
                rigs.add(o.parent)
    keep = set(rigs)
    for o in scene.objects:
        if any(m.type == "ARMATURE" and m.object in rigs for m in getattr(o, "modifiers", [])):
            keep.add(o)
    for o in list(keep):
        keep.update(o.children_recursive)
    # props held with constraints (Child Of, Copy Transforms...) instead of parenting
    for o in scene.objects:
        if any(getattr(c, "target", None) in keep for c in o.constraints):
            keep.add(o)
            keep.update(o.children_recursive)
    return keep


def on_transparent(scene, context):
    render = scene.render
    if scene.fs_transparent:
        scene["fs_transp_prev"] = json.dumps({
            "film": render.film_transparent, "format": render.image_settings.file_format,
            "color": render.image_settings.color_mode})
        keep = character_objects(scene)
        hidden = [o.name for o in scene.objects
                  if o.type in RENDER_TYPES and o not in keep and not o.hide_render
                  and not o.name.startswith("WGT_fs_")]
        for name in hidden:
            scene.objects[name].hide_render = True
        scene["fs_transp_hidden"] = json.dumps(hidden)
        render.film_transparent = True
        render.image_settings.file_format = "PNG"
        render.image_settings.color_mode = "RGBA"
    else:
        for name in json.loads(scene.get("fs_transp_hidden", "[]")):
            o = scene.objects.get(name)
            if o:
                o.hide_render = False
        prev = json.loads(scene.get("fs_transp_prev", "{}"))
        if prev:
            render.film_transparent = prev["film"]
            render.image_settings.file_format = prev["format"]
            render.image_settings.color_mode = prev["color"]
        for k in ("fs_transp_hidden", "fs_transp_prev"):
            if k in scene:
                del scene[k]


# Photo studio: backdrop (cyclorama or Fortnite-style burst) and light presets, placed from the camera's point of view

STUDIO_COLL = "FS Studio"
RARITIES = {   # bright centre, dark edge (linear colours)
    "UNCOMMON": ("Uncommon", (0.45, 0.85, 0.2), (0.02, 0.15, 0.02)),
    "RARE": ("Rare", (0.25, 0.7, 1.0), (0.01, 0.06, 0.25)),
    "EPIC": ("Epic", (0.8, 0.35, 1.0), (0.12, 0.02, 0.3)),
    "LEGENDARY": ("Legendary", (1.0, 0.6, 0.15), (0.35, 0.08, 0.01)),
    "MYTHIC": ("Mythic", (1.0, 0.85, 0.3), (0.3, 0.18, 0.02)),
    "ICON": ("Icon", (0.3, 1.0, 0.95), (0.01, 0.2, 0.25)),
}
# preset -> light name -> (toward camera, to the side, up, watts, size, colour); missing lights are switched off
LIGHT_PRESETS = {
    "SOFT": {"FS Key": (2.0, 1.6, 1.0, 200, 1.5, (1, 0.97, 0.92)), "FS Fill": (2.2, -1.8, 0.3, 70, 2.0, (0.92, 0.96, 1)),
             "FS Rim": (-2.0, -0.8, 1.5, 180, 1.0, (1, 1, 1))},
    "DRAMATIC": {"FS Key": (1.2, 2.2, 1.4, 300, 0.5, (1, 0.9, 0.8)), "FS Fill": (2.0, -2.0, 0.3, 10, 2.0, (1, 1, 1)),
                 "FS Rim": (-1.8, -1.2, 1.2, 450, 0.4, (0.7, 0.85, 1))},
    "NEON": {"FS Key": (2.5, 0.0, 0.5, 40, 2.0, (1, 1, 1)), "FS Rim": (-1.2, 1.6, 0.6, 550, 0.6, (1, 0.15, 0.6)),
             "FS Rim 2": (-1.2, -1.6, 0.6, 550, 0.6, (0.1, 0.75, 1))},
}
STUDIO_LIGHTS = ("FS Key", "FS Fill", "FS Rim", "FS Rim 2")


def studio_collection(scene):
    coll = bpy.data.collections.get(STUDIO_COLL) or bpy.data.collections.new(STUDIO_COLL)
    if coll.name not in scene.collection.children:
        scene.collection.children.link(coll)
    return coll


def studio_object(scene, name, mesh_builder):
    ob = bpy.data.objects.get(name)
    if ob is None:
        me = bpy.data.meshes.new(name)
        mesh_builder(me)
        ob = bpy.data.objects.new(name, me)
        studio_collection(scene).objects.link(ob)
    return ob


def build_cyc_mesh(me, width=14.0, floor=7.0, radius=2.0, height=9.0, steps=16):
    """Floor that curves up into a back wall (+Y), like a photo studio cyclorama."""
    profile = [(-floor, 0.0), (0.0, 0.0)]
    profile += [(radius * math.sin(a), radius - radius * math.cos(a))
                for a in (math.pi / 2 * i / steps for i in range(1, steps + 1))]
    profile.append((radius, height))
    verts = [(x, y, z) for x in (-width / 2, width / 2) for (y, z) in profile]
    n = len(profile)
    faces = [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)]
    me.from_pydata(verts, [], faces)
    for p in me.polygons:
        p.use_smooth = True


def build_plane_mesh(me):
    me.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])


def cyc_material(color):
    mat = bpy.data.materials.get("FS Backdrop Studio") or bpy.data.materials.new("FS Backdrop Studio")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*color, 1)
        bsdf.inputs["Roughness"].default_value = 0.85
    mat.diffuse_color = (*color, 1)
    return mat


def mix_socket(sockets, name):
    """The colour socket of a Mix node (it has float, vector and colour sockets with the same names)."""
    return next(s for s in sockets if s.name == name and s.type == "RGBA")


def burst_material(bright, dark, scale):
    """Emission: radial glow (bright centre -> dark edge) with faint rays, like a Fortnite item card."""
    mat = bpy.data.materials.get("FS Backdrop Burst") or bpy.data.materials.new("FS Backdrop Burst")
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    if "FS radius" not in nodes:
        nodes.clear()
        coord = nodes.new("ShaderNodeTexCoord")
        length = nodes.new("ShaderNodeVectorMath"); length.operation = "LENGTH"
        radius = nodes.new("ShaderNodeMath"); radius.operation = "MULTIPLY"; radius.name = "FS radius"
        ramp = nodes.new("ShaderNodeValToRGB"); ramp.name = "FS ramp"
        ramp.color_ramp.interpolation = "EASE"
        angle = nodes.new("ShaderNodeTexGradient"); angle.gradient_type = "RADIAL"
        rays = nodes.new("ShaderNodeMath"); rays.operation = "MULTIPLY"; rays.inputs[1].default_value = 2 * math.pi * 14
        sine = nodes.new("ShaderNodeMath"); sine.operation = "SINE"
        ray_k = nodes.new("ShaderNodeMath"); ray_k.operation = "MULTIPLY"; ray_k.inputs[1].default_value = 0.06
        fade = nodes.new("ShaderNodeMath"); fade.operation = "SUBTRACT"; fade.inputs[0].default_value = 1.0
        ray_f = nodes.new("ShaderNodeMath"); ray_f.operation = "MULTIPLY"; ray_f.use_clamp = True
        mix = nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.blend_type = "ADD"; mix.name = "FS rays"
        emit = nodes.new("ShaderNodeEmission")
        out = nodes.new("ShaderNodeOutputMaterial")
        links.new(coord.outputs["Object"], length.inputs[0])
        links.new(length.outputs["Value"], radius.inputs[0])
        links.new(radius.outputs[0], ramp.inputs["Fac"])
        links.new(coord.outputs["Object"], angle.inputs["Vector"])
        links.new(angle.outputs["Fac"], rays.inputs[0])
        links.new(rays.outputs[0], sine.inputs[0])
        links.new(sine.outputs[0], ray_k.inputs[0])
        links.new(radius.outputs[0], fade.inputs[1])
        links.new(ray_k.outputs[0], ray_f.inputs[0])
        links.new(fade.outputs[0], ray_f.inputs[1])
        links.new(ray_f.outputs[0], mix.inputs["Factor"])
        links.new(ramp.outputs["Color"], mix_socket(mix.inputs, "A"))
        links.new(mix_socket(mix.outputs, "Result"), emit.inputs["Color"])
        links.new(emit.outputs["Emission"], out.inputs["Surface"])
    nodes["FS radius"].inputs[1].default_value = scale
    ramp = nodes["FS ramp"].color_ramp
    ramp.elements[0].position, ramp.elements[0].color = 0.0, (*bright, 1)
    ramp.elements[1].position, ramp.elements[1].color = 1.0, (*dark, 1)
    mix_socket(nodes["FS rays"].inputs, "B").default_value = (*bright, 1)
    mat.diffuse_color = (*[(b + d) / 2 for b, d in zip(bright, dark)], 1)
    return mat


def set_material(ob, mat):
    if ob.data.materials:
        ob.data.materials[0] = mat
    else:
        ob.data.materials.append(mat)


def studio_target(scene, context):
    last = json.loads(scene.get("fs_cam_last", "{}"))
    arm = bpy.data.objects.get(last.get("arm", "")) or find_armature(context)
    return arm if arm is not None and arm.type == "ARMATURE" else None


WORLD_DIM = 0.2   # sky/HDRI light kept while a studio light preset is on


def dim_world(scene, on):
    """Turns the world (sky/HDRI) light down while studio lights are used; restores it when they are off."""
    world = scene.world
    if world is None or not world.use_nodes or world.name in ADDON_WORLDS:   # add-on worlds stay as set
        return
    saved = json.loads(world.get("fs_strength", "{}"))
    backgrounds = [n for n in world.node_tree.nodes if n.type == "BACKGROUND"]
    if on and not saved:
        saved = {n.name: n.inputs["Strength"].default_value for n in backgrounds}
        world["fs_strength"] = json.dumps(saved)
        for n in backgrounds:
            n.inputs["Strength"].default_value = saved[n.name] * WORLD_DIM
    elif not on and saved:
        for n in backgrounds:
            if n.name in saved:
                n.inputs["Strength"].default_value = saved[n.name]
        del world["fs_strength"]


# Random scenery (Ruins, Hearts): rebuilt from a seed, laid out inside what the camera sees behind the character

SCENERY_COLL = "FS Scenery"
SCENERY_MODES = ("HEARTS", "FLOWERS", "DIAMONDS", "LINES")


def clear_scenery():
    coll = bpy.data.collections.get(SCENERY_COLL)
    if coll is None:
        return
    meshes = {ob.data for ob in coll.objects if ob.type == "MESH"}
    lights = {ob.data for ob in coll.objects if ob.type == "LIGHT"}
    for ob in list(coll.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for me in meshes:
        if me.users == 0:
            bpy.data.meshes.remove(me)
    for lamp in lights:
        if lamp.users == 0:
            bpy.data.lights.remove(lamp)


def scenery_collection(scene):
    coll = bpy.data.collections.get(SCENERY_COLL) or bpy.data.collections.new(SCENERY_COLL)
    if coll.name not in scene.collection.children:
        scene.collection.children.link(coll)
    return coll


def surface(name, color, rough=0.8, glow=0.0, bumpy=False):
    """Principled material (made once, colour refreshed every time)."""
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = rough
    if "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (*color, 1)
        bsdf.inputs["Emission Strength"].default_value = glow
    if bumpy and "FS noise" not in nodes:
        noise = nodes.new("ShaderNodeTexNoise"); noise.name = "FS noise"
        noise.inputs["Scale"].default_value = 6.0
        bump = nodes.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = 0.35
        links.new(noise.outputs["Fac"], bump.inputs["Height"])
        links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    mat.diffuse_color = (*color, 1)
    return mat


def sky_material(name, top, bottom):
    """Emission gradient from bottom to top of a camera-facing plane (local Y is up)."""
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    if "FS sky" not in nodes:
        nodes.clear()
        coord = nodes.new("ShaderNodeTexCoord")
        sep = nodes.new("ShaderNodeSeparateXYZ")
        remap = nodes.new("ShaderNodeMapRange")
        remap.inputs["From Min"].default_value, remap.inputs["From Max"].default_value = -1.0, 1.0
        ramp = nodes.new("ShaderNodeValToRGB"); ramp.name = "FS sky"
        emit = nodes.new("ShaderNodeEmission")
        out = nodes.new("ShaderNodeOutputMaterial")
        links.new(coord.outputs["Object"], sep.inputs[0])
        links.new(sep.outputs["Y"], remap.inputs["Value"])
        links.new(remap.outputs["Result"], ramp.inputs["Fac"])
        links.new(ramp.outputs["Color"], emit.inputs["Color"])
        links.new(emit.outputs["Emission"], out.inputs["Surface"])
    ramp = nodes["FS sky"].color_ramp
    ramp.elements[0].color, ramp.elements[1].color = (*bottom, 1), (*top, 1)
    mat.diffuse_color = (*[(a + b) / 2 for a, b in zip(top, bottom)], 1)
    return mat


class ViewFrame:
    """Where things land on screen: depth behind the character, u/v = -1..1 across the frame."""

    def __init__(self, scene, cam, chest, floor_z):
        m = cam.matrix_world
        self.pos = m.translation.copy()
        self.right, self.up = m.col[0].xyz.normalized(), m.col[1].xyz.normalized()
        self.view = -m.col[2].xyz.normalized()
        rx, ry = scene.render.resolution_x, scene.render.resolution_y
        t = math.tan(cam.data.angle / 2)
        self.tan_h, self.tan_v = (t, t * ry / rx) if rx >= ry else (t * rx / ry, t)
        self.base = (chest - self.pos).dot(self.view)
        self.floor_z = floor_z
        flat = Vector((self.view.x, self.view.y, 0))
        self.flat = flat.normalized() if flat.length > 1e-4 else Vector((0, 1, 0))   # horizontal "away from camera"
        self.yaw = math.atan2(self.flat.y, self.flat.x)

    def point(self, depth, u, v):
        dist = self.base + depth
        return self.pos + self.view * dist + self.right * (u * dist * self.tan_h) + self.up * (v * dist * self.tan_v)

    def ground(self, depth, u):
        p = self.point(depth, u, 0.0)
        p.z = self.floor_z
        return p

    def facing(self, p):
        """Rotation that turns local +Z toward the camera with +Y up."""
        return (self.pos - p).to_track_quat("Z", "Y")


class Builder:
    """Collects boxes/cylinders/spheres into one mesh per material."""

    def __init__(self):
        self.bm = bmesh.new()
        self.tube_verts, self.tube_faces = [], []

    def box(self, centre, size, rot):
        m = Matrix.Translation(centre) @ rot.to_matrix().to_4x4() @ Matrix.Diagonal((*size, 1.0))
        bmesh.ops.create_cube(self.bm, size=1.0, matrix=m)

    def cylinder(self, centre, radius, length, rot, segments=12, jagged=None):
        m = Matrix.Translation(centre) @ rot.to_matrix().to_4x4()
        res = bmesh.ops.create_cone(self.bm, cap_ends=True, segments=segments, radius1=radius, radius2=radius,
                                    depth=length, matrix=m)
        if jagged:   # broken top: jitter the upper ring along the column's axis
            axis = rot @ Vector((0, 0, 1))
            for v in res["verts"]:
                if (v.co - centre).dot(axis) > length * 0.49:
                    v.co += axis * jagged.uniform(-0.25, 0.08) * radius * 2

    def cone(self, centre, r1, r2, length, rot, segments=10):
        m = Matrix.Translation(centre) @ rot.to_matrix().to_4x4()
        bmesh.ops.create_cone(self.bm, cap_ends=True, segments=segments, radius1=r1, radius2=r2, depth=length, matrix=m)

    def blob(self, centre, radii, rot=Quaternion(), subdivisions=2):
        m = Matrix.Translation(centre) @ rot.to_matrix().to_4x4() @ Matrix.Diagonal((*radii, 1.0))
        bmesh.ops.create_icosphere(self.bm, subdivisions=subdivisions, radius=1.0, matrix=m)

    def taper(self, a, b, r1, r2, segments=8):
        """Tube from point a (radius r1) to point b (radius r2): branches and trunks.
        Collected as plain vertex rings (bmesh.ops per branch gets slower as the mesh grows: thousands of branches)."""
        d = b - a
        length = d.length
        if length < 1e-6:
            return
        z = d / length
        x = z.orthogonal().normalized()
        y = z.cross(x)
        start = len(self.tube_verts)
        ring = [(x * math.cos(t) + y * math.sin(t)) for t in (math.tau * i / segments for i in range(segments))]
        self.tube_verts += [a + o * r1 for o in ring] + [b + o * r2 for o in ring]
        self.tube_faces += [(start + i, start + (i + 1) % segments, start + segments + (i + 1) % segments, start + segments + i)
                            for i in range(segments)]
        self.tube_faces.append(tuple(range(start + segments, start + 2 * segments)))   # end cap

    def rod(self, a, b, radius, segments=8):
        """Cylinder from point a to point b."""
        d = b - a
        self.cylinder((a + b) / 2, radius, d.length, Vector((0, 0, 1)).rotation_difference(d), segments)

    def sphere(self, centre, radius):
        bmesh.ops.create_icosphere(self.bm, subdivisions=1, radius=radius, matrix=Matrix.Translation(centre))

    def finish(self, coll, name, mat, smooth=False):
        if self.tube_verts:
            verts = [self.bm.verts.new(v) for v in self.tube_verts]
            for f in self.tube_faces:
                self.bm.faces.new([verts[i] for i in f])
        me = bpy.data.meshes.new(name)
        self.bm.to_mesh(me)
        self.bm.free()
        if smooth:
            for p in me.polygons:
                p.use_smooth = True
        me.materials.append(mat)
        ob = bpy.data.objects.new(name, me)
        coll.objects.link(ob)
        return ob


def camera_plane(coll, frame, name, depth, mat):
    me = bpy.data.meshes.new(name)
    build_plane_mesh(me)
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    centre = frame.point(depth, 0, 0)
    dist = frame.base + depth
    ob.location = centre
    ob.rotation_euler = frame.facing(centre).to_euler()
    ob.scale = (dist * frame.tan_h * 1.6, dist * frame.tan_v * 1.6, 1)
    return ob


def heart_mesh():
    """Puffy heart, about 2 units wide, front face +Z."""
    me = bpy.data.meshes.get("FS Heart")
    if me:
        return me
    bm = bmesh.new()
    pts = []
    for i in range(48):
        t = 2 * math.pi * i / 48
        x = 16 * math.sin(t) ** 3
        y = 13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)
        pts.append(bm.verts.new((x / 16, (y + 2.5) / 16, -0.15)))
    face = bm.faces.new(pts)
    ext = bmesh.ops.extrude_face_region(bm, geom=[face], use_keep_orig=True)   # keep the back face
    bmesh.ops.translate(bm, vec=(0, 0, 0.3), verts=[v for v in ext["geom"] if isinstance(v, bmesh.types.BMVert)])
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.12, segments=3, profile=0.5, affect="EDGES", clamp_overlap=True)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("FS Heart")
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    me.materials.append(None)
    return me


def candy(name, colour):
    """Glossy clear-coated, slightly translucent (jelly-like) material."""
    mat = surface(name, colour, 0.3, glow=0.03)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    for key, value in (("Coat Weight", 1.0), ("Coat Roughness", 0.04), ("Subsurface Weight", 0.35)):
        if key in bsdf.inputs:
            bsdf.inputs[key].default_value = value
    if "Subsurface Radius" in bsdf.inputs:
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.25, 0.3)
    return mat


def build_hearts(coll, frame, rng, s, floor, keep_clear):
    camera_plane(coll, frame, "FS Hearts Sky", 16, sky_material("FS Hearts Sky", (1.0, 0.55, 0.72), (1.0, 0.86, 0.9)))
    colours = [candy(f"FS Heart {i}", c) for i, c in enumerate(
        ((1.0, 0.12, 0.42), (0.9, 0.04, 0.1), (1.0, 0.5, 0.72), (0.85, 0.08, 0.55)))]
    me = heart_mesh()
    for i in range(48):
        depth = rng.uniform(0.6, 10.0)
        p = frame.point(depth, rng.uniform(-1.15, 1.15), rng.uniform(-1.15, 1.15))
        p.z = max(p.z, frame.floor_z + 0.15 * s)
        size = (0.07 + 0.05 * depth) * rng.uniform(0.7, 1.4) * s
        ob = bpy.data.objects.new(f"FS Heart {i:02d}", me)
        coll.objects.link(ob)
        ob.material_slots[0].link = "OBJECT"
        ob.material_slots[0].material = rng.choice(colours)
        tilt = Euler((rng.uniform(-0.35, 0.35), rng.uniform(-0.35, 0.35), rng.uniform(-0.45, 0.45))).to_quaternion()
        ob.rotation_mode = "QUATERNION"
        ob.rotation_quaternion = frame.facing(p) @ tilt
        ob.location, ob.scale = p, (size, size, size)
    sparkle = Builder()
    for _ in range(80):
        depth = rng.uniform(0.3, 9.0)
        sparkle.sphere(frame.point(depth, rng.uniform(-1.2, 1.2), rng.uniform(-1.2, 1.2)), (0.006 + 0.003 * depth) * s)
    sparkle.finish(coll, "FS Hearts Sparkles", surface("FS Sparkle", (1.0, 0.85, 0.95), 0.3, glow=8.0), smooth=True)


# Photo realism: textured materials, render settings, world clean-up

def textured(name, colors, scale=4.0, rough=0.85, bump=0.4, cracks=False, moss=None, sss=0.0):
    """Noise-varied colour (2-3 tones) + bump + contact shadows (AO); optional stone cracks and moss on top faces."""
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    if "FS tex" not in nodes:
        nodes.clear()
        out = nodes.new("ShaderNodeOutputMaterial")
        bsdf = nodes.new("ShaderNodeBsdfPrincipled"); bsdf.name = "FS bsdf"
        coord = nodes.new("ShaderNodeTexCoord")
        noise = nodes.new("ShaderNodeTexNoise"); noise.name = "FS tex"
        noise.inputs["Detail"].default_value, noise.inputs["Roughness"].default_value = 8.0, 0.62
        ramp = nodes.new("ShaderNodeValToRGB"); ramp.name = "FS tex ramp"
        bmp = nodes.new("ShaderNodeBump"); bmp.name = "FS tex bump"
        ao = nodes.new("ShaderNodeAmbientOcclusion"); ao.inputs["Distance"].default_value = 0.25
        links.new(coord.outputs["Object"], noise.inputs["Vector"])
        links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
        colour, height = ramp.outputs["Color"], noise.outputs["Fac"]
        if cracks:   # dark grooves along stone edges
            vor = nodes.new("ShaderNodeTexVoronoi"); vor.feature = "DISTANCE_TO_EDGE"; vor.name = "FS cracks"
            vor.inputs["Scale"].default_value = scale * 0.8
            edge = nodes.new("ShaderNodeMapRange"); edge.inputs["From Max"].default_value = 0.05
            groove = nodes.new("ShaderNodeMix"); groove.data_type = "RGBA"
            mix_socket(groove.inputs, "A").default_value = (0.05, 0.045, 0.04, 1)
            deep = nodes.new("ShaderNodeMath"); deep.operation = "MULTIPLY"
            links.new(coord.outputs["Object"], vor.inputs["Vector"])
            links.new(vor.outputs["Distance"], edge.inputs["Value"])
            links.new(edge.outputs["Result"], groove.inputs["Factor"])
            links.new(colour, mix_socket(groove.inputs, "B"))
            links.new(height, deep.inputs[0])
            links.new(edge.outputs["Result"], deep.inputs[1])
            colour, height = mix_socket(groove.outputs, "Result"), deep.outputs[0]
        if moss:     # moss on upward-facing surfaces, broken up by noise
            geo = nodes.new("ShaderNodeNewGeometry")
            sep = nodes.new("ShaderNodeSeparateXYZ")
            up = nodes.new("ShaderNodeMapRange")
            up.inputs["From Min"].default_value, up.inputs["From Max"].default_value = 0.45, 0.9
            patches = nodes.new("ShaderNodeTexNoise"); patches.inputs["Scale"].default_value = 2.5
            amount = nodes.new("ShaderNodeMath"); amount.operation = "MULTIPLY"; amount.use_clamp = True
            boost = nodes.new("ShaderNodeMath"); boost.operation = "MULTIPLY"; boost.inputs[1].default_value = 1.8
            green = nodes.new("ShaderNodeMix"); green.data_type = "RGBA"; green.name = "FS moss"
            links.new(geo.outputs["Normal"], sep.inputs[0])
            links.new(sep.outputs["Z"], up.inputs["Value"])
            links.new(patches.outputs["Fac"], boost.inputs[0])
            links.new(up.outputs["Result"], amount.inputs[0])
            links.new(boost.outputs[0], amount.inputs[1])
            links.new(amount.outputs[0], green.inputs["Factor"])
            links.new(colour, mix_socket(green.inputs, "A"))
            colour = mix_socket(green.outputs, "Result")
        links.new(colour, ao.inputs["Color"])
        links.new(ao.outputs["Color"], bsdf.inputs["Base Color"])
        links.new(height, bmp.inputs["Height"])
        links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
        links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    nodes["FS tex"].inputs["Scale"].default_value = scale
    ramp = nodes["FS tex ramp"].color_ramp
    while len(ramp.elements) < len(colors):
        ramp.elements.new(0.5)
    for i, (el, c) in enumerate(zip(ramp.elements, colors)):
        el.position = 0.3 + 0.4 * i / max(1, len(colors) - 1)
        el.color = (*c, 1)
    nodes["FS tex bump"].inputs["Strength"].default_value = bump
    bsdf = nodes["FS bsdf"]
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Subsurface Weight"].default_value = sss
    if moss and "FS moss" in nodes:
        mix_socket(nodes["FS moss"].inputs, "B").default_value = (*moss, 1)
    mat.diffuse_color = (*[sum(c[i] for c in colors) / len(colors) for i in range(3)], 1)
    return mat


SKY_WORLD = "FS Sky World"   # used by the removed outdoor themes; kept so older files get cleaned up
ADDON_WORLDS = (SKY_WORLD, "FS Gem World", "FS Thumb World")   # worlds the add-on swaps in (the user's own is restored)


def restore_world(scene):
    if scene.world is not None and scene.world.name in ADDON_WORLDS and "fs_orig_world" in scene:
        orig = bpy.data.worlds.get(scene["fs_orig_world"])
        if orig is None:
            # files saved by older versions lost the unused original world: give them a plain grey one, not black
            orig = bpy.data.worlds.new("World")
            orig.use_nodes = True
            orig.node_tree.nodes["Background"].inputs["Color"].default_value = (0.05, 0.05, 0.05, 1)
        orig.use_fake_user = False
        scene.world = orig
        del scene["fs_orig_world"]
    for name in ("FS Sun", "FS Fog"):
        ob = bpy.data.objects.get(name)
        if ob:
            ob.hide_render = ob.hide_viewport = True


PHOTO_SETTINGS = (("use_raytracing", True), ("use_shadows", True), ("use_fast_gi", True),
                  ("use_volumetric_shadows", True), ("volumetric_end", 150.0))


def photo_settings(scene, on):
    """EEVEE ray tracing, soft shadows, GI and fog while a backdrop is used; the old values come back after."""
    eevee = scene.eevee
    saved = json.loads(scene.get("fs_photo_prev", "{}"))
    if on and not saved:
        saved = {k: getattr(eevee, k) for k, _ in PHOTO_SETTINGS if hasattr(eevee, k)}
        saved["taa_render_samples"] = eevee.taa_render_samples
        saved["look"] = scene.view_settings.look
        scene["fs_photo_prev"] = json.dumps(saved)
        for k, v in PHOTO_SETTINGS:
            if hasattr(eevee, k):
                setattr(eevee, k, v)
        eevee.taa_render_samples = max(eevee.taa_render_samples, 64)
        for look in ("AgX - Medium High Contrast", "Medium High Contrast"):
            try:
                scene.view_settings.look = look
                break
            except TypeError:
                pass
    elif not on and saved:
        for k, v in saved.items():
            if k == "look":
                try:
                    scene.view_settings.look = v
                except TypeError:
                    pass
            elif hasattr(eevee, k):
                setattr(eevee, k, v)
        del scene["fs_photo_prev"]


class Batch:
    """Many copies of one small template mesh, merged into a single mesh.
    Copies are only recorded as matrices; NumPy transforms them all at once in finish() (tens of thousands of leaves)."""

    def __init__(self, template):
        verts, self.tfaces = template[0], template[1]
        # optional third item: one value per template vertex, stored as the "FS fade" attribute (colour gradients)
        self.tfade = np.array(template[2], dtype=np.float32) if len(template) > 2 else None
        self.tverts = np.array([(v[0], v[1], v[2], 1.0) for v in verts], dtype=np.float32)
        self.mats, self.chunks = [], []

    def add(self, matrix):
        self.mats.append(matrix)

    def add_many(self, matrices):
        """matrices: NumPy array (k, 4, 4)."""
        self.chunks.append(matrices)

    def finish(self, coll, name, mat, smooth=True):
        me = bpy.data.meshes.new(name)
        parts = self.chunks + ([np.array(self.mats, dtype=np.float32)] if self.mats else [])
        m = np.concatenate(parts) if parts else np.zeros((0, 4, 4), dtype=np.float32)   # (k, 4, 4)
        k, n = len(m), len(self.tverts)
        if k:
            co = np.einsum("kij,nj->kni", m, self.tverts)[:, :, :3].reshape(-1)
            totals_one = np.array([len(f) for f in self.tfaces], dtype=np.int32)
            loops_one = np.array([i for f in self.tfaces for i in f], dtype=np.int32)
            loops = (loops_one[None, :] + (np.arange(k, dtype=np.int32) * n)[:, None]).reshape(-1)
            totals = np.tile(totals_one, k)
            starts = np.concatenate(([0], np.cumsum(totals)[:-1])).astype(np.int32)
            me.vertices.add(k * n)
            me.vertices.foreach_set("co", co)
            me.loops.add(len(loops))
            me.loops.foreach_set("vertex_index", loops)
            me.polygons.add(len(totals))
            me.polygons.foreach_set("loop_start", starts)
            me.polygons.foreach_set("loop_total", totals)
            me.update(calc_edges=True)
            if smooth:
                me.polygons.foreach_set("use_smooth", np.ones(len(totals), dtype=bool))
            if self.tfade is not None:
                attr = me.attributes.new("FS fade", "FLOAT", "POINT")
                attr.data.foreach_set("value", np.tile(self.tfade, k))
        me.materials.append(mat)
        ob = bpy.data.objects.new(name, me)
        coll.objects.link(ob)
        return ob


# Roses & sparkle: the shoujo-manga "handsome guy" shot, roses blooming around the frame, sparkles everywhere

def _rose_petal(verts, faces, fades, angle, t, cols=9, rows=8):
    """One rose petal around the flower axis (+Z). t = 0 innermost (tall, wrapped tight) .. 1 outermost (open, reflexed).
    The petal is walked from its base up: it opens outward, its tip bends back, the side edges roll back into points,
    the middle bulges (cupped) and the rim waves. `fades` gets 0 at the base .. 1 at the rim, for the colour gradient."""
    start = len(verts)
    r0 = 0.03 + 0.22 * t ** 0.8                    # where the petal grows from
    length = 0.42 + 0.22 * t
    span = 2.8 - 1.3 * t                           # how far it wraps around (radians): inner petals hug the bud
    open_base = math.radians(3 + 68 * t ** 1.8)    # outer petals lean out
    reflex = 0.55 * t ** 1.5                       # tips bend back
    roll = 0.12 * t ** 0.5                         # side edges roll back
    profile = []                                   # (radial, z) of the petal's centre line, rows points
    rad, z = r0, 0.0
    for j in range(rows):
        b = j / (rows - 1)
        profile.append((rad, z, b))
        tilt = open_base + reflex * b * b
        step = length / (rows - 1)
        rad += math.sin(tilt) * step
        z += math.cos(tilt) * step
    for rad, z, b in profile:
        widen = 0.3 + 0.7 * math.sin(math.pi / 2 * min(1.0, b * 1.35))   # narrow claw at the base, broad top
        for i in range(cols):
            a = i / (cols - 1) * 2 - 1
            phi = angle + a * span / 2 * widen
            r = rad + 0.035 * (1 - a * a) * math.sin(math.pi * b)          # cupped
            r += roll * abs(a) ** 3 * b ** 3                                # rolled-back edges
            zz = z - roll * 0.6 * abs(a) ** 3 * b ** 3
            r += 0.012 * math.sin(a * math.pi * 3 + angle) * b ** 4 * (0.3 + t)   # wavy rim
            verts.append(Vector((r * math.cos(phi), r * math.sin(phi), zz)))
            fades.append(min(1.0, 0.45 * b + 0.3 * t * b + 0.12 * abs(a) * b))
    for j in range(rows - 1):
        for i in range(cols - 1):
            v = start + j * cols + i
            faces.append((v, v + 1, v + cols + 1, v + cols))


def _rose():
    """High-centred rose head about 1 unit across: 30 petals on a golden-angle spiral."""
    verts, faces, fades = [], [], []
    n = 30
    for i in range(n):
        _rose_petal(verts, faces, fades, math.radians(137.5) * i, i / (n - 1))
    # scale to exactly 1 unit across, and sink it so the open outer ring sits near z = 0 (+Z faces the camera)
    width = 2 * max(Vector((v.x, v.y)).length for v in verts)
    verts = [v / width for v in verts]
    lowest = min(v.z for v in verts)
    return [v - Vector((0, 0, lowest + 0.15)) for v in verts], faces, fades


def _single_petal():
    verts, faces, fades = [], [], []
    _rose_petal(verts, faces, fades, 0.0, 0.7)
    centre = sum(verts, Vector()) / len(verts)
    width = max((v - centre).length for v in verts) * 2
    return [(v - centre) / width for v in verts], faces, fades


def _rose_leaf():
    """Compound rose leaf, 1 unit long along +X: a stalk and five serrated, pointed oval leaflets."""
    verts, faces = [], []

    def leaflet(cx, cy, along, size):
        start = len(verts)
        verts.append(Vector((cx, cy, 0.01)))
        for k in range(40):
            a = k * math.tau / 40
            tooth = 1.0 + 0.03 * (-1) ** k                      # finely serrated edge
            point = 1.0 + 0.25 * max(0.0, math.cos(a)) ** 8     # pointed tip
            x, y = math.cos(a) * size * point * tooth, math.sin(a) * size * 0.6 * tooth
            verts.append(Vector((cx + x * math.cos(along) - y * math.sin(along), cy + x * math.sin(along) + y * math.cos(along),
                                 -0.04 * size * (math.sin(a) ** 2))))   # leaflet folds a little along its midrib
        faces.extend((start, start + 1 + k, start + 1 + (k + 1) % 40) for k in range(40))
    start = len(verts)
    verts += [Vector((0, -0.01, 0)), Vector((0, 0.01, 0)), Vector((0.95, 0.008, 0)), Vector((0.95, -0.008, 0))]
    faces.append((start, start + 3, start + 2, start + 1))
    leaflet(0.98, 0.0, 0.0, 0.2)
    for x, size in ((0.38, 0.15), (0.68, 0.18)):
        leaflet(x, 0.15, 0.7, size)
        leaflet(x, -0.15, -0.7, size)
    return verts, faces


def _star():
    """Four-point twinkle (long cross) with a smaller diagonal cross behind it, facing +Z."""
    verts = [Vector((0, 0, 0))]
    for k in range(16):
        a = k * math.tau / 16
        r = (1.0, 0.07, 0.42, 0.07)[k % 4]   # long tip, waist, short diagonal tip, waist
        verts.append(Vector((r * math.cos(a), r * math.sin(a), 0)))
    return verts, [(0, 1 + k, 1 + (k + 1) % 16) for k in range(16)]


def _disc():
    verts = [Vector((0, 0, 0))] + [Vector((math.cos(a), math.sin(a), 0)) for a in (k * math.tau / 32 for k in range(32))]
    return verts, [(0, 1 + k, 1 + (k + 1) % 32) for k in range(32)]


def petal_material(name, deep, pale):
    """Rose petal: deeper colour at the base and centre fading to a pale rim (from the 'FS fade' attribute),
    faint veins, velvet sheen and strong light-through (subsurface) so the petals glow."""
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    if "FS petal ramp" not in nodes:
        nodes.clear()
        fade = nodes.new("ShaderNodeAttribute"); fade.attribute_name = "FS fade"
        ramp = nodes.new("ShaderNodeValToRGB"); ramp.name = "FS petal ramp"
        coord = nodes.new("ShaderNodeTexCoord")
        veins = nodes.new("ShaderNodeTexWave"); veins.wave_type = "RINGS"
        veins.inputs["Scale"].default_value, veins.inputs["Distortion"].default_value = 18.0, 4.0
        vein_mix = nodes.new("ShaderNodeMix"); vein_mix.data_type = "RGBA"; vein_mix.blend_type = "MULTIPLY"
        vein_mix.inputs["Factor"].default_value = 0.08
        bsdf = nodes.new("ShaderNodeBsdfPrincipled"); bsdf.name = "FS petal bsdf"
        out = nodes.new("ShaderNodeOutputMaterial")
        links.new(fade.outputs["Fac"], ramp.inputs["Fac"])
        links.new(coord.outputs["Object"], veins.inputs["Vector"])
        links.new(ramp.outputs["Color"], mix_socket(vein_mix.inputs, "A"))
        links.new(veins.outputs["Color"], mix_socket(vein_mix.inputs, "B"))
        links.new(mix_socket(vein_mix.outputs, "Result"), bsdf.inputs["Base Color"])
        links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        for key, value in (("Roughness", 0.5), ("Subsurface Weight", 0.4), ("Subsurface Scale", 0.02),
                           ("Sheen Weight", 0.5), ("Sheen Roughness", 0.35)):
            if key in bsdf.inputs:
                bsdf.inputs[key].default_value = value
        if "Subsurface Radius" in bsdf.inputs:
            bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.45, 0.35)
    ramp = nodes["FS petal ramp"].color_ramp
    if len(ramp.elements) < 3:
        ramp.elements.new(0.6)
    mid = tuple(d * 0.55 + p * 0.45 for d, p in zip(deep, pale))
    for el, (pos, colour) in zip(ramp.elements, ((0.0, deep), (0.6, mid), (1.0, pale))):
        el.position, el.color = pos, (*colour, 1)
    mat.diffuse_color = (*[(a + b) / 2 for a, b in zip(deep, pale)], 1)
    return mat


PASTEL_ROSES = {   # name -> (deep centre, pale rim)
    "Blush": ((0.95, 0.36, 0.5), (1.0, 0.76, 0.81)),
    "Peach": ((1.0, 0.45, 0.28), (1.0, 0.8, 0.68)),
    "Lavender": ((0.56, 0.4, 0.9), (0.86, 0.78, 1.0)),
    "Cream": ((1.0, 0.74, 0.42), (1.0, 0.92, 0.78)),
    "Sky": ((0.4, 0.58, 1.0), (0.78, 0.87, 1.0)),
}


def glowing(name, colour, strength, alpha=1.0):
    """Pure light (sparkles, bokeh); alpha < 1 makes it see-through."""
    mat = surface(name, colour, 0.5, glow=strength)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0, 0, 0, 1)
    bsdf.inputs["Alpha"].default_value = alpha
    if alpha < 1 and hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    return mat


def build_flowers(coll, frame, rng, s, floor, keep_clear):
    camera_plane(coll, frame, "FS Roses Sky", 9, sky_material("FS Roses Sky", (0.82, 0.62, 0.86), (0.97, 0.88, 0.93)))
    reds = PASTEL_ROSES
    rose_t, petal_t = _rose(), _single_petal()
    roses = {k: Batch(rose_t) for k in reds}
    loose = {k: Batch(petal_t) for k in reds}
    leaves, stars, bokeh = Batch(_rose_leaf()), Batch(_star()), Batch(_disc())
    main = rng.choice(list(reds))   # one colour leads, the others mix in

    def face_cam(p, tilt):
        q = frame.facing(p) @ Euler((rng.uniform(-tilt, tilt), rng.uniform(-tilt, tilt), rng.uniform(0, math.tau))).to_quaternion()
        return q.to_matrix().to_4x4()
    # roses bloom around the edge of the frame (a ring), leaving the face clear; a few close up in the corners
    for i in range(40):
        a = rng.uniform(0, math.tau)
        ring = rng.uniform(0.72, 1.15)
        u, v = ring * math.cos(a), ring * math.sin(a)
        depth = rng.uniform(-0.6, 0.2) if (abs(u) > 0.85 and abs(v) > 0.5) else rng.uniform(0.2, 2.5)
        p = frame.point(depth, u, v)
        dist = frame.base + depth
        size = dist * frame.tan_v * rng.uniform(0.28, 0.44)   # the rose mesh is exactly 1 unit across
        colour = main if rng.random() < 0.65 else rng.choice(list(reds))
        rot = face_cam(p, 0.6)
        roses[colour].add(Matrix.Translation(p) @ rot @ Matrix.Scale(size, 4))
        for _l in range(rng.randint(2, 3)):   # rose leaves peeking out from behind the head
            la = rng.uniform(0, math.tau)
            leaves.add(Matrix.Translation(p) @ rot @ Matrix.Rotation(la, 4, "Z") @ Matrix.Translation((size * 0.3, 0, -size * 0.25))
                       @ Matrix.Rotation(rng.uniform(0.0, 0.35), 4, "Y") @ Matrix.Scale(size * rng.uniform(0.55, 0.75), 4))
    # loose petals drifting across the frame
    for _ in range(60):
        depth = rng.uniform(-0.3, 4.0)
        p = frame.point(depth, rng.uniform(-1.1, 1.1), rng.uniform(-1.1, 1.1))
        size = (frame.base + depth) * frame.tan_v * rng.uniform(0.05, 0.08)
        rot = Euler((rng.uniform(0, math.tau), rng.uniform(0, math.tau), rng.uniform(0, math.tau))).to_matrix().to_4x4()
        loose[main if rng.random() < 0.7 else rng.choice(list(reds))].add(Matrix.Translation(p) @ rot @ Matrix.Scale(size, 4))
    # sparkles: four-point twinkles of many sizes, more of them around the character
    for _ in range(110):
        depth = rng.uniform(-0.4, 3.0)
        u, v = rng.gauss(0, 0.6), rng.gauss(0.1, 0.55)
        if depth < 0.3 and abs(u) < 0.3 and v > -0.15:   # nothing in front of the face
            continue
        p = frame.point(depth, u, v)
        size = (frame.base + depth) * frame.tan_v * rng.choice((0.012, 0.02, 0.03, 0.05, 0.08))
        rot = frame.facing(p) @ Quaternion((0, 0, 1), rng.uniform(-0.15, 0.15))
        stars.add(Matrix.Translation(p) @ rot.to_matrix().to_4x4() @ Matrix.Scale(size, 4))
    glitter = Builder()
    for _ in range(220):
        depth = rng.uniform(-0.4, 5.0)
        glitter.sphere(frame.point(depth, rng.uniform(-1.2, 1.2), rng.uniform(-1.2, 1.2)), (frame.base + depth) * frame.tan_v * 0.004)
    # soft out-of-focus light circles far behind
    for _ in range(26):
        depth = rng.uniform(3.0, 7.5)
        p = frame.point(depth, rng.uniform(-1.2, 1.2), rng.uniform(-1.2, 1.2))
        size = (frame.base + depth) * frame.tan_v * rng.uniform(0.06, 0.16)
        bokeh.add(Matrix.Translation(p) @ frame.facing(p).to_matrix().to_4x4() @ Matrix.Scale(size, 4))
    for k, (deep, pale) in reds.items():
        mat = petal_material(f"FS Rose {k}", deep, pale)
        roses[k].finish(coll, f"FS Roses {k}", mat)
        loose[k].finish(coll, f"FS Rose Petals {k}", mat)
    leaves.finish(coll, "FS Roses Leaves", textured(
        "FS Rose Leaf", ((0.05, 0.16, 0.05), (0.1, 0.27, 0.08), (0.16, 0.32, 0.1)), 8.0, 0.3, 0.0, sss=0.2), smooth=False)
    stars.finish(coll, "FS Roses Sparkles", glowing("FS Twinkle", (1.0, 0.96, 0.88), 30.0), smooth=False)
    glitter.finish(coll, "FS Roses Glitter", glowing("FS Glitter", (1.0, 0.9, 0.95), 20.0), smooth=True)
    bokeh.finish(coll, "FS Roses Bokeh", glowing("FS Bokeh", (1.0, 0.8, 0.9), 1.5, alpha=0.35), smooth=False)


def _zip_rings(bm, a, b):
    """Triangles between two closed rings of vertices with any counts (each sorted by angle)."""
    def ang(v):
        return math.atan2(v.co.y, v.co.x) % math.tau
    a = sorted(a, key=ang)
    b = sorted(b, key=ang)
    if len(b) == 1:
        for i in range(len(a)):
            bm.faces.new((a[i], a[(i + 1) % len(a)], b[0]))
        return
    i = j = 0
    while i < len(a) or j < len(b):
        ai, bj = a[i % len(a)], b[j % len(b)]
        next_a = ang(a[(i + 1) % len(a)]) + (math.tau if i + 1 >= len(a) else 0)
        next_b = ang(b[(j + 1) % len(b)]) + (math.tau if j + 1 >= len(b) else 0)
        if j >= len(b) or (i < len(a) and next_a <= next_b):
            bm.faces.new((ai, a[(i + 1) % len(a)], bj))
            i += 1
        else:
            bm.faces.new((ai, b[(j + 1) % len(b)], bj))
            j += 1


def gem_mesh():
    """Round brilliant cut, about 2 units wide, table up: table, star/kite crown facets, girdle, pavilion, culet."""
    me = bpy.data.meshes.get("FS Gem Brilliant")
    if me:
        return me
    bm = bmesh.new()
    rings = []
    # (height, radius, vertex count, angle offset) from the table down to the culet point
    for z, r, n, off in ((0.34, 0.56, 8, 0.0), (0.21, 0.83, 8, math.pi / 8), (0.03, 1.0, 16, 0.0),
                         (-0.03, 1.0, 16, 0.0), (-0.42, 0.5, 8, math.pi / 8), (-0.86, 0.0, 1, 0.0)):
        rings.append([bm.verts.new((r * math.cos(off + k * math.tau / n), r * math.sin(off + k * math.tau / n), z))
                      for k in range(n)])
    bm.faces.new(sorted(rings[0], key=lambda v: math.atan2(v.co.y, v.co.x)))   # table
    for upper, lower in zip(rings, rings[1:]):
        _zip_rings(bm, upper, lower)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("FS Gem Brilliant")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(None)
    return me


GEMS = {   # name -> (tint, IOR): diamonds are almost clear, coloured stones deeper
    "Diamond": ((0.97, 0.98, 1.0), 2.42), "Sapphire": ((0.15, 0.35, 1.0), 1.77), "Ruby": ((1.0, 0.08, 0.2), 1.77),
    "Emerald": ((0.1, 0.85, 0.4), 1.58), "Amethyst": ((0.65, 0.3, 1.0), 1.54), "Pink": ((1.0, 0.45, 0.75), 1.6),
}


def gem_material(name, colour, ior):
    """Clear glass with ray-traced refraction (EEVEE) and strong reflections."""
    mat = surface(name, colour, 0.0)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    # a faint inner glow in the gem's colour keeps its outline readable even when blurred
    for key, value in (("Transmission Weight", 1.0), ("IOR", ior), ("Coat Weight", 0.0), ("Specular IOR Level", 1.0),
                       ("Emission Strength", 0.25)):
        if key in bsdf.inputs:
            bsdf.inputs[key].default_value = value
    for attr, value in (("surface_render_method", "DITHERED"), ("use_raytrace_refraction", True),
                        ("thickness_mode", "SPHERE"), ("use_backface_culling", False)):
        if hasattr(mat, attr):
            setattr(mat, attr, value)
    return mat


GEM_WORLD = "FS Gem World"


def gem_world(scene):
    """Jewellery-studio surroundings: soft violet-grey with many bright soft-box bands, so every facet has
    something bright to reflect/refract (the gems look as bright as the room around them)."""
    world = bpy.data.worlds.get(GEM_WORLD) or bpy.data.worlds.new(GEM_WORLD)
    world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    if "FS bands" not in nodes:
        nodes.clear()
        coord = nodes.new("ShaderNodeTexCoord")
        bands = nodes.new("ShaderNodeTexWave"); bands.name = "FS bands"
        bands.wave_type, bands.bands_direction = "BANDS", "Z"
        bands.inputs["Scale"].default_value, bands.inputs["Distortion"].default_value = 2.2, 3.0
        sharp = nodes.new("ShaderNodeValToRGB")
        bg = nodes.new("ShaderNodeBackground")
        out = nodes.new("ShaderNodeOutputWorld")
        links.new(coord.outputs["Generated"], bands.inputs["Vector"])
        links.new(bands.outputs["Fac"], sharp.inputs["Fac"])
        links.new(sharp.outputs["Color"], bg.inputs["Color"])
        links.new(bg.outputs["Background"], out.inputs["Surface"])
    bands = nodes["FS bands"]
    bands.inputs["Scale"].default_value = 3.5
    ramp = next(n for n in nodes if n.type == "VALTORGB").color_ramp
    ramp.elements[0].position, ramp.elements[1].position = 0.6, 0.72
    ramp.elements[0].color = (0.12, 0.1, 0.17, 1)
    ramp.elements[1].color = (14.0, 14.0, 15.0, 1)
    if scene.world is not world:
        if scene.world is None or scene.world.name not in ADDON_WORLDS:
            scene["fs_orig_world"] = scene.world.name if scene.world else ""
            if scene.world:
                scene.world.use_fake_user = True   # unused worlds are dropped on save; keep the user's one
        scene.world = world


def glints(scene, on):
    """Compositor star streaks on the brightest highlights (the 'sparkle' of jewellery photos)."""
    if not hasattr(scene, "compositing_node_group"):
        return
    saved = json.loads(scene.get("fs_glint_prev", "{}"))
    if on and not saved:
        prev = scene.compositing_node_group
        scene["fs_glint_prev"] = json.dumps({"group": prev.name if prev else "", "use": scene.render.use_compositing})
        ng = bpy.data.node_groups.get("FS Glints")
        if ng is None:
            ng = bpy.data.node_groups.new("FS Glints", "CompositorNodeTree")
            ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
            layers = ng.nodes.new("CompositorNodeRLayers")
            glare = ng.nodes.new("CompositorNodeGlare")
            out = ng.nodes.new("NodeGroupOutput")
            for key, value in (("Type", "Streaks"), ("Quality", "High"), ("Threshold", 4.0), ("Streaks", 4),
                               ("Fade", 0.88), ("Strength", 0.5), ("Size", 0.25)):
                try:
                    glare.inputs[key].default_value = value
                except (KeyError, TypeError, ValueError):
                    pass
            ng.links.new(layers.outputs["Image"], glare.inputs["Image"])
            ng.links.new(glare.outputs["Image"], out.inputs[0])
        scene.compositing_node_group = ng
        scene.render.use_compositing = True
    elif not on and saved:
        scene.compositing_node_group = bpy.data.node_groups.get(saved["group"]) if saved["group"] else None
        scene.render.use_compositing = saved["use"]
        del scene["fs_glint_prev"]


def build_diamonds(coll, frame, rng, s, floor, keep_clear):
    camera_plane(coll, frame, "FS Diamonds Sky", 18, sky_material("FS Diamonds Sky", (0.16, 0.1, 0.38), (0.5, 0.38, 0.78)))
    mats = [gem_material(f"FS Gem {name}", tint, ior) for name, (tint, ior) in GEMS.items()]
    weights = [4, 1, 1, 1, 1, 1]   # mostly diamonds
    me = gem_mesh()
    spots = []
    # "hero" gems in a ring around the frame at the character's distance: they stay sharp when the
    # background is blurred (the camera focuses on the head), so the shot still reads as diamonds
    for _ in range(16):
        a = rng.uniform(0, math.tau)
        ring = rng.uniform(0.72, 1.1)
        depth = rng.uniform(-0.12, 0.08)   # close to the focus distance: sharp even with a wide-open close-up lens
        dist = frame.base + depth
        spots.append((frame.point(depth, ring * math.cos(a), ring * math.sin(a)), dist * frame.tan_v * rng.uniform(0.07, 0.12)))
    for _ in range(24):   # more gems further back
        depth = rng.uniform(1.0, 9.0)
        spots.append((frame.point(depth, rng.uniform(-1.15, 1.15), rng.uniform(-1.15, 1.15)),
                      (0.05 + 0.04 * depth) * rng.uniform(0.7, 1.5) * s))
    for i, (p, size) in enumerate(spots):
        ob = bpy.data.objects.new(f"FS Gem {i:02d}", me)
        coll.objects.link(ob)
        ob.material_slots[0].link = "OBJECT"
        ob.material_slots[0].material = rng.choices(mats, weights)[0]
        # mostly table-toward-camera, tipped at different angles so facets catch different lights
        tilt = Euler((rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9), rng.uniform(0, math.tau))).to_quaternion()
        ob.rotation_mode = "QUATERNION"
        ob.rotation_quaternion = frame.facing(p) @ tilt
        ob.location, ob.scale = p, (size, size, size)
    sparkle = Builder()
    for _ in range(45):
        depth = rng.uniform(1.0, 10.0)
        sparkle.sphere(frame.point(depth, rng.uniform(-1.2, 1.2), rng.uniform(-1.2, 1.2)), (0.003 + 0.002 * depth) * s)
    sparkle.finish(coll, "FS Diamonds Sparkles", surface("FS Star", (0.9, 0.95, 1.0), 0.3, glow=12.0), smooth=True)
    # small hard lights around the camera: each facet that faces one flashes (weak, so the character isn't washed out)
    for k in range(5):
        a = -0.9 + k * 0.45
        lamp = bpy.data.lights.new(f"FS Gem Light {k}", "SPOT")
        lamp.energy, lamp.spot_size, lamp.shadow_soft_size = 220, math.radians(60), 0.02
        ob = bpy.data.objects.new(f"FS Gem Light {k}", lamp)
        coll.objects.link(ob)
        ob.location = frame.pos + frame.right * (a * 2.2) + frame.up * (0.8 + 0.6 * (k % 2)) - frame.view * 0.5
        ob.rotation_euler = (frame.point(4, 0, 0) - ob.location).to_track_quat("-Z", "Y").to_euler()


def lines_material(seed, background):
    """Manga speed lines: random-width rays toward the centre, the middle left clear."""
    mat = bpy.data.materials.get("FS Speed Lines") or bpy.data.materials.new("FS Speed Lines")
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    if "FS lines noise" not in nodes:
        nodes.clear()
        coord = nodes.new("ShaderNodeTexCoord")
        angle = nodes.new("ShaderNodeTexGradient"); angle.gradient_type = "RADIAL"
        count = nodes.new("ShaderNodeMath"); count.operation = "MULTIPLY"; count.inputs[1].default_value = 420.0
        shift = nodes.new("ShaderNodeMath"); shift.operation = "ADD"; shift.name = "FS lines seed"
        noise = nodes.new("ShaderNodeTexNoise"); noise.name = "FS lines noise"
        noise.noise_dimensions = "1D"; noise.inputs["Scale"].default_value = 1.0; noise.inputs["Detail"].default_value = 0.0
        cut = nodes.new("ShaderNodeValToRGB"); cut.color_ramp.interpolation = "CONSTANT"
        cut.color_ramp.elements[0].color = (0, 0, 0, 1); cut.color_ramp.elements[1].position = 0.6
        length = nodes.new("ShaderNodeVectorMath"); length.operation = "LENGTH"
        fade = nodes.new("ShaderNodeMapRange"); fade.name = "FS lines fade"
        both = nodes.new("ShaderNodeMath"); both.operation = "MULTIPLY"
        mix = nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.name = "FS lines mix"
        emit = nodes.new("ShaderNodeEmission")
        out = nodes.new("ShaderNodeOutputMaterial")
        links.new(coord.outputs["Object"], angle.inputs["Vector"])
        links.new(angle.outputs["Fac"], count.inputs[0])
        links.new(count.outputs[0], shift.inputs[0])
        links.new(shift.outputs[0], noise.inputs["W"])
        links.new(noise.outputs["Fac"], cut.inputs["Fac"])
        links.new(coord.outputs["Object"], length.inputs[0])
        links.new(length.outputs["Value"], fade.inputs["Value"])
        links.new(cut.outputs["Color"], both.inputs[0])
        links.new(fade.outputs["Result"], both.inputs[1])
        links.new(both.outputs[0], mix.inputs["Factor"])
        links.new(mix_socket(mix.outputs, "Result"), emit.inputs["Color"])
        links.new(emit.outputs["Emission"], out.inputs["Surface"])
    nodes["FS lines seed"].inputs[1].default_value = seed * 7.13
    lum = 0.3 * background[0] + 0.6 * background[1] + 0.1 * background[2]
    line = (1.0, 1.0, 1.0) if lum < 0.35 else (0.01, 0.01, 0.01)
    mix = nodes["FS lines mix"]
    mix_socket(mix.inputs, "A").default_value = (*background, 1)
    mix_socket(mix.inputs, "B").default_value = (*line, 1)
    mat.diffuse_color = (*background, 1)
    return mat


def build_lines(coll, frame, rng, s, floor, keep_clear, seed=0, background=(0.95, 0.95, 0.95)):
    depth = 1.5
    centre = frame.point(depth, 0, 0)
    dist = frame.base + depth
    size = dist * max(frame.tan_h, frame.tan_v) * 1.5
    mat = lines_material(seed, background)
    clear = dist * frame.tan_v * 0.42 / size     # clear circle around the character, in plane units
    fade = mat.node_tree.nodes["FS lines fade"]
    fade.inputs["From Min"].default_value, fade.inputs["From Max"].default_value = clear, clear * 1.7
    me = bpy.data.meshes.new("FS Speed Lines")
    build_plane_mesh(me)
    me.materials.append(mat)
    ob = bpy.data.objects.new("FS Speed Lines", me)
    coll.objects.link(ob)
    ob.location = centre
    ob.rotation_euler = frame.facing(centre).to_euler()
    ob.scale = (size, size, 1)


SCENERY_BUILDERS = {"HEARTS": build_hearts, "FLOWERS": build_flowers, "DIAMONDS": build_diamonds, "LINES": build_lines}


def build_scenery(scene, arm, cam, chest, floor, s):
    clear_scenery()
    coll = scenery_collection(scene)
    frame = ViewFrame(scene, cam, chest, floor.z)
    args = (coll, frame, random.Random(scene.fs_seed), s, floor, floor.copy())
    if scene.fs_backdrop == "LINES":
        build_lines(*args, seed=scene.fs_seed, background=tuple(scene.fs_backdrop_color))
    else:
        SCENERY_BUILDERS[scene.fs_backdrop](*args)
    for ob in coll.objects:
        ob.hide_render = scene.fs_transparent


def set_dof(scene, arm, cam):
    dof = cam.data.dof
    dof.use_dof = scene.fs_dof
    if scene.fs_dof:
        dof.focus_object = arm
        if "focus_subtarget" in dof.bl_rna.properties and "head" in arm.data.bones:
            dof.focus_subtarget = "head"
        # portrait lenses shoot wide open, full-body shots a little closed down (like a real photographer)
        lens = cam.data.lens
        dof.aperture_fstop = 1.8 if lens >= 100 else 2.0 if lens >= 80 else 2.8
        dof.aperture_blades = 7


class FS_OT_randomize(bpy.types.Operator):
    bl_idname = "face_sliders.randomize"
    bl_label = "Randomize"
    bl_description = "Build a new random layout of the scenery"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        context.scene.fs_seed = random.randint(1, 99999)   # the update rebuilds the scenery
        return {"FINISHED"}


def update_studio(scene, context):
    """Places the backdrop and lights for the current camera. Called on every Studio change and camera button."""
    arm = studio_target(scene, context)
    if arm is None:
        return
    if scene.camera is None:
        add_render_camera(context, arm)
    cam = scene.camera
    floor = arm.matrix_world.translation.copy()
    s = (arm.data.bones["head"].head_local.z / 1.52) if "head" in arm.data.bones else 1.0
    chest = floor + Vector((0, 0, 1.25 * s))
    to_cam = cam.matrix_world.translation - chest
    flat = Vector((to_cam.x, to_cam.y, 0))
    d = flat.normalized() if flat.length > 1e-4 else Vector((0, -1, 0))
    side = d.cross(Vector((0, 0, 1)))

    cyc = bpy.data.objects.get("FS Backdrop Studio")
    burst = bpy.data.objects.get("FS Backdrop Burst")
    mode = scene.fs_backdrop
    if mode == "CYC":
        cyc = studio_object(scene, "FS Backdrop Studio", build_cyc_mesh)
        set_material(cyc, cyc_material(tuple(scene.fs_backdrop_color)))
        cyc.location = floor - d * 1.2          # wall starts 1.2 m behind the character, floor runs toward the camera
        cyc.rotation_euler = (0, 0, math.atan2(-d.y, -d.x) - math.pi / 2)
    if mode == "BURST":
        burst = studio_object(scene, "FS Backdrop Burst", build_plane_mesh)
        view = -(cam.matrix_world.to_3x3() @ Vector((0, 0, 1))).normalized()
        dist = (chest - cam.matrix_world.translation).length + 2.5
        half = dist * math.tan(cam.data.angle / 2) * 1.6
        burst.location = cam.matrix_world.translation + view * dist
        burst.rotation_euler = (-view).to_track_quat("Z", "Y").to_euler()
        burst.scale = (half, half, 1)
        # sensor fit AUTO: camera.angle covers the longer side of the frame
        half_v = dist * math.tan(cam.data.angle / 2) * min(1.0, scene.render.resolution_y / scene.render.resolution_x)
        _, bright, dark = RARITIES[scene.fs_rarity]
        set_material(burst, burst_material(bright, dark, half / (half_v * 1.5)))
    for ob, want in ((cyc, "CYC"), (burst, "BURST")):
        if ob is not None:
            off = mode != want
            ob.hide_viewport = off
            ob.hide_render = off or scene.fs_transparent
    if mode in SCENERY_MODES:
        build_scenery(scene, arm, cam, chest, floor, s)
    else:
        clear_scenery()
    photo_settings(scene, mode != "NONE")
    restore_world(scene)   # also cleans up the sky/sun/fog left by the removed outdoor themes in older files
    if mode == "DIAMONDS":
        gem_world(scene)
    glints(scene, mode in ("DIAMONDS", "FLOWERS"))
    set_dof(scene, arm, cam)

    dim_world(scene, scene.fs_light != "KEEP")
    if scene.fs_light != "KEEP":
        preset = LIGHT_PRESETS[scene.fs_light]
        coll = studio_collection(scene)
        for name in STUDIO_LIGHTS:
            lo = bpy.data.objects.get(name)
            if name not in preset:
                if lo:
                    lo.hide_render = lo.hide_viewport = True
                continue
            if lo is None:
                lo = bpy.data.objects.new(name, bpy.data.lights.new(name, "AREA"))
                coll.objects.link(lo)
            a, b, h, watts, size, color = preset[name]
            lo.data.energy, lo.data.color = watts, color
            if lo.data.type == "AREA":
                lo.data.size = size
            lo.location = chest + d * a + side * b + Vector((0, 0, h))
            lo.rotation_euler = (chest - lo.location).to_track_quat("-Z", "Y").to_euler()
            lo.hide_render = lo.hide_viewport = False


class FS_OT_fit_studio(bpy.types.Operator):
    bl_idname = "face_sliders.fit_studio"
    bl_label = "Fit to camera"
    bl_description = "Move the backdrop and studio lights to match where the camera is now (use after Free camera)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        update_studio(context.scene, context)
        return {"FINISHED"}


def ensure_camera(scene):
    cam = bpy.data.objects.get("FS Render Camera")
    if cam is None:
        cam = bpy.data.objects.new("FS Render Camera", bpy.data.cameras.new("FS Render Camera"))
        scene.collection.objects.link(cam)
    scene.camera = cam
    return cam


def bone_world(arm, name):
    return arm.matrix_world @ arm.pose.bones[name].matrix.translation


def shot_frame(arm, shot):
    """(centre, height) of the area a shot shows, from the posed bones."""
    bones = arm.data.bones
    floor = arm.matrix_world.translation.z
    s = (bones["head"].head_local.z / 1.52) if "head" in bones else 1.0
    head = bone_world(arm, "head") if "head" in bones else arm.matrix_world.translation + Vector((0, 0, 1.52))
    top = head.z + 0.21 * s
    if shot in ("FULL", "KNEE"):   # keep raised hands in the frame
        top = max([top] + [bone_world(arm, n).z + 0.24 * s for n in ("hand_l", "hand_r") if n in bones])
    lows = {
        "feet": floor,
        "knee": min((bone_world(arm, n).z for n in ("calf_l", "calf_r") if n in bones), default=floor + 0.5) - 0.05 * s,
        "chest": bone_world(arm, "spine_03").z if "spine_03" in bones else head.z - 0.4 * s,
        "chin": (bone_world(arm, "FACIAL_C_Chin").z if "FACIAL_C_Chin" in bones else head.z - 0.08 * s) - 0.03 * s,
    }
    bottom = lows[CAMERA_SHOTS[shot][2]]
    if shot == "FACE" and "FACIAL_C_NoseTip" in bones:
        centre = (head + bone_world(arm, "FACIAL_C_NoseTip")) / 2
    elif shot in ("BUST", "FACE"):
        centre = head.copy()
    else:
        centre = arm.matrix_world.translation.copy()
    centre.z = (top + bottom) / 2
    return centre, top - bottom


def add_render_camera(context, arm, shot="FULL", angle="THREE_Q"):
    scene = context.scene
    label, lens, _, margin = CAMERA_SHOTS[shot]
    _, yaw, low = CAMERA_ANGLES[angle]
    res_x, res_y = CAMERA_SIZES[scene.fs_cam_size][1:]
    center, height = shot_frame(arm, shot)
    # sensor fit AUTO: the 36 mm sensor spans the longer side, so a wide frame has a smaller vertical half-size
    half_sensor_v = 18 * min(1.0, res_y / res_x)
    fov_v = 2 * math.atan(half_sensor_v / lens)
    dist = (height * margin / 2) / math.tan(fov_v / 2)
    scene["fs_cam_last"] = json.dumps({"arm": arm.name, "shot": shot})
    forward = (arm.matrix_world.to_3x3() @ Vector(FWD)).normalized()
    side = (arm.matrix_world.to_3x3() @ Vector(OUT)).normalized()
    y = math.radians(yaw)
    direction = forward * math.cos(y) + side * math.sin(y)
    if low:
        direction = (direction + Vector((0, 0, -0.45))).normalized()
    pos = center + direction * dist

    cam = ensure_camera(scene)
    cam.data.lens, cam.data.sensor_fit = lens, "AUTO"
    cam.location = pos
    cam.rotation_euler = (center - pos).to_track_quat("-Z", "Y").to_euler()
    scene.render.resolution_x, scene.render.resolution_y = res_x, res_y
    scene.render.resolution_percentage = 100

    if not any(o.type == "LIGHT" for o in scene.objects):
        for name, ltype, energy, offs in (("FS Key", "AREA", 300, (1.5, -2.0, 1.2)), ("FS Fill", "AREA", 120, (-2.0, -1.5, 0.6)),
                                          ("FS Rim", "AREA", 200, (0.5, 2.5, 1.5))):
            light = bpy.data.lights.new(name, ltype)
            light.energy, light.size = energy, 2.0
            lo = bpy.data.objects.new(name, light)
            scene.collection.objects.link(lo)
            lo.location = center + Vector(offs)
            lo.rotation_euler = (center - lo.location).to_track_quat("-Z", "Y").to_euler()
    return cam


# UEFN thumbnails. Sizes from Epic's "Making Thumbnails and Videos" page (required to publish from 2026-10-22):
# landscape 1920x1080 and portrait 1440x1920, each "with art and logo" and "art-only"; island name logo 1440x608
# transparent PNG; keep ~15% (200 px) at the top and bottom free, game UI covers it.
# The background and logo pictures are never edited: they are laid over/under the render in the compositor with
# colour management set to pass-through ("Standard", no look, no dither). Only the character's lights change.

THUMB_SIZES = {"PORTRAIT": ("Portrait 1440x1920", 1440, 1920), "LANDSCAPE": ("Landscape 1920x1080", 1920, 1080),
               "LOGO": ("Logo 1440x608", 1440, 608)}
THUMB_SAFE = 0.15
THUMB_LIGHTS = ("FS Thumb Key", "FS Thumb Fill", "FS Thumb Rim")
THUMB_WORLD = "FS Thumb World"
THUMB_GROUP = "FS Thumbnail"


def thumb_layout(size_key, place, share, logo_aspect):
    """(logo box, character box) as (x0, y0, x1, y1), 0..1 with y up, both inside the safe band."""
    _, w, h = THUMB_SIZES[size_key]
    lo, hi, m = THUMB_SAFE, 1 - THUMB_SAFE, 0.04
    lw = share
    lh = lw * w / logo_aspect / h
    if lh > 0.45:   # very tall logos: shrink so the character keeps room
        lw, lh = lw * 0.45 / lh, 0.45
    if place == "LEFT":
        return (m, lo, m + lw, lo + lh), (m + lw + 0.02, lo, 1 - m, hi)
    if place == "RIGHT":
        return (1 - m - lw, lo, 1 - m, lo + lh), (m, lo, 1 - m - lw - 0.02, hi)
    if place == "TOP":
        return (0.5 - lw / 2, hi - lh, 0.5 + lw / 2, hi), (m, lo, 1 - m, hi - lh - 0.01)
    return (0.5 - lw / 2, lo, 0.5 + lw / 2, lo + lh), (m, lo + lh + 0.01, 1 - m, hi)


def load_picture(path):
    path = bpy.path.abspath(path)
    if not path or not os.path.isfile(path):
        return None
    return bpy.data.images.load(path, check_existing=True)


def background_light(img):
    """Where the light in the picture comes from and what colour it is (read only; the picture is not changed)."""
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    rgb = px.reshape(h, w, 4)[::6, ::6, :3]
    lin = rgb if img.is_float else np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    lum = lin @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    peak = float(np.quantile(lum, 0.98))
    ys, xs = np.nonzero(lum >= peak)
    rows = lin.shape[0]
    return {"ambient": lin.reshape(-1, 3).mean(0), "top": lin[int(rows * 0.65):].reshape(-1, 3).mean(0),
            "key": lin[ys, xs].mean(0), "key_x": float(xs.mean() / lum.shape[1]), "key_y": float(ys.mean() / rows),
            "level": float(lum.mean()), "peak": peak}


def tint(colour):
    c = np.maximum(np.array(colour, dtype=np.float64), 1e-4)
    return tuple(float(v) for v in c / c.max())


def thumb_lighting(scene, arm, cam, info):
    """Lights the character like the place in the background: key light from the picture's bright side in its colour,
    fill in the picture's average colour, rim in its sky colour; world ambient = the picture's average."""
    s = (arm.data.bones["head"].head_local.z / 1.52) if "head" in arm.data.bones else 1.0
    chest = arm.matrix_world.translation + Vector((0, 0, 1.25 * s))
    to_cam = cam.matrix_world.translation - chest
    d = Vector((to_cam.x, to_cam.y, 0)).normalized()
    screen_right = cam.matrix_world.col[0].xyz.normalized()
    side = (info["key_x"] - 0.5) * 2
    # thumbnails render with "Standard" colour (no highlight roll-off), so keep the lights moderate or skin clips to white
    key_energy = 120 * min(1.0, max(0.4, info["peak"] / 0.8))
    lights = {
        "FS Thumb Key": (chest + d * 1.4 + screen_right * (side * 2.4) + Vector((0, 0, 0.4 + 1.6 * info["key_y"])),
                         key_energy, tint(info["key"]), 1.2),
        "FS Thumb Fill": (chest + d * 2.2 - screen_right * (side * 1.8) + Vector((0, 0, 0.2)),
                          key_energy * 0.3 * min(1.0, info["level"] / max(info["peak"], 1e-3) * 2), tint(info["ambient"]), 2.5),
        "FS Thumb Rim": (chest - d * 2.0 + screen_right * (side * 1.0) + Vector((0, 0, 1.6)), key_energy * 0.5,
                         tint(info["top"]), 1.0),
    }
    coll = studio_collection(scene)
    for name, (pos, energy, colour, size) in lights.items():
        lo = bpy.data.objects.get(name)
        if lo is None:
            lo = bpy.data.objects.new(name, bpy.data.lights.new(name, "AREA"))
            coll.objects.link(lo)
        lo.data.energy, lo.data.color, lo.data.size = energy, colour, size
        lo.location = pos
        lo.rotation_euler = (chest - pos).to_track_quat("-Z", "Y").to_euler()
        lo.hide_render = lo.hide_viewport = False
    world = bpy.data.worlds.get(THUMB_WORLD) or bpy.data.worlds.new(THUMB_WORLD)
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (*[float(v) for v in info["ambient"]], 1)
    bg.inputs["Strength"].default_value = 0.5
    if scene.world is not world:
        if scene.world is None or scene.world.name not in ADDON_WORLDS:
            scene["fs_orig_world"] = scene.world.name if scene.world else ""
            if scene.world:
                scene.world.use_fake_user = True
        scene.world = world


def character_points(scene):
    """World positions of (a sample of) every posed character vertex."""
    deps = bpy.context.evaluated_depsgraph_get()
    parts = []
    for ob in character_objects(scene):
        if ob.type != "MESH" or ob.hide_render:
            continue
        ev = ob.evaluated_get(deps)
        me = ev.to_mesh()
        co = np.empty(len(me.vertices) * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        ev.to_mesh_clear()
        m = np.array(ob.matrix_world, dtype=np.float32)
        parts.append(co.reshape(-1, 3)[::3] @ m[:3, :3].T + m[:3, 3])
    return np.concatenate(parts) if parts else None


def frame_into(cam, pts, box, res_x, res_y, direction):
    """Moves the camera (distance, then lens shift) until every character point lands inside `box`."""
    data = cam.data
    data.sensor_fit, data.lens = "AUTO", 50
    tan_long = 18 / data.lens
    tan_x, tan_y = (tan_long, tan_long * res_y / res_x) if res_x >= res_y else (tan_long * res_x / res_y, tan_long)
    lo, hi = pts.min(0), pts.max(0)
    centre = Vector(((lo + hi) / 2).tolist())
    bw, bh = (box[2] - box[0]) * 0.97, (box[3] - box[1]) * 0.97
    dist = 3.0
    data.shift_x = data.shift_y = 0.0

    def project():
        r = np.array(cam.matrix_world.to_3x3(), dtype=np.float64)
        local = (pts - np.array(cam.matrix_world.translation)) @ r
        depth = np.maximum(-local[:, 2], 1e-4)
        return 0.5 + local[:, 0] / depth / (2 * tan_x), 0.5 + local[:, 1] / depth / (2 * tan_y)
    for _ in range(8):
        cam.location = centre + direction * dist
        cam.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        u, v = project()
        dist *= max((u.max() - u.min()) / bw, (v.max() - v.min()) / bh)
    cam.location = centre + direction * dist
    bpy.context.view_layer.update()
    u, v = project()
    longest = max(res_x, res_y)
    data.shift_x = ((u.min() + u.max()) / 2 - (box[0] + box[2]) / 2) * res_x / longest
    data.shift_y = ((v.min() + v.max()) / 2 - (box[1] + box[3]) / 2) * res_y / longest
    u = u - data.shift_x * longest / res_x
    v = v - data.shift_y * longest / res_y
    return float(u.min()), float(v.min()), float(u.max()), float(v.max())


def thumb_compositor(scene, bg_img, logo_img, logo_box, res_x, res_y, with_logo=True):
    """Background (scaled to fill, never recoloured) + rendered character + logo (scaled to its box, never recoloured)."""
    ng = bpy.data.node_groups.get(THUMB_GROUP)
    if ng is None:
        ng = bpy.data.node_groups.new(THUMB_GROUP, "CompositorNodeTree")
        ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    ng.nodes.clear()
    nodes, links = ng.nodes, ng.links
    layers = nodes.new("CompositorNodeRLayers")
    out = nodes.new("NodeGroupOutput")
    result = layers.outputs["Image"]
    if bg_img is not None:
        bg = nodes.new("CompositorNodeImage"); bg.image = bg_img
        fit = nodes.new("CompositorNodeScale")
        fit.inputs["Type"].default_value, fit.inputs["Frame Type"].default_value = "Render Size", "Crop"
        # same size as the output: copy pixels 1:1; otherwise enlarge/shrink evenly (no stretching)
        fit.inputs["Interpolation"].default_value = "Nearest" if tuple(bg_img.size) == (res_x, res_y) else "Bicubic"
        # repeat the edge pixels when sampling past the border, or the outermost pixels come out half transparent
        fit.inputs["Extension X"].default_value = fit.inputs["Extension Y"].default_value = "Extend"
        over = nodes.new("CompositorNodeAlphaOver")
        links.new(bg.outputs["Image"], fit.inputs["Image"])
        links.new(fit.outputs["Image"], over.inputs["Background"])
        links.new(result, over.inputs["Foreground"])
        result = over.outputs["Image"]
    if logo_img is not None and logo_box is not None:
        logo = nodes.new("CompositorNodeImage"); logo.image = logo_img
        size = nodes.new("CompositorNodeScale"); size.name = "FS logo size"
        size.inputs["Type"].default_value = "Relative"
        move = nodes.new("CompositorNodeTranslate"); move.name = "FS logo move"
        move.inputs["Interpolation"].default_value = "Nearest"
        over = nodes.new("CompositorNodeAlphaOver"); over.name = "FS logo over"
        over.inputs["Factor"].default_value = 1.0 if with_logo else 0.0
        links.new(logo.outputs["Image"], size.inputs["Image"])
        links.new(size.outputs["Image"], move.inputs["Image"])
        links.new(result, over.inputs["Background"])
        links.new(move.outputs["Image"], over.inputs["Foreground"])
        result = over.outputs["Image"]
    links.new(result, out.inputs[0])
    scene.compositing_node_group = ng
    scene.render.use_compositing = True
    scene["fs_thumb_logo_box"] = list(logo_box) if logo_box else []
    fit_logo_nodes(scene)


def fit_logo_nodes(scene):
    """Logo size/position in pixels of the render as it is now (the Resolution % can change after OK)."""
    ng = bpy.data.node_groups.get(THUMB_GROUP)
    box = list(scene.get("fs_thumb_logo_box", []))
    if ng is None or not box or "FS logo size" not in ng.nodes:
        return
    pct = scene.render.resolution_percentage / 100
    res_x, res_y = scene.render.resolution_x * pct, scene.render.resolution_y * pct
    logo_img = next((n.image for n in ng.nodes if n.bl_idname == "CompositorNodeImage" and n.outputs["Image"].links
                     and n.outputs["Image"].links[0].to_node.name == "FS logo size"), None)
    if logo_img is None or not logo_img.size[0]:
        return
    size, move = ng.nodes["FS logo size"], ng.nodes["FS logo move"]
    k = (box[2] - box[0]) * res_x / logo_img.size[0]
    size.inputs["X"].default_value = size.inputs["Y"].default_value = k
    size.inputs["Interpolation"].default_value = "Nearest" if abs(k - 1) < 1e-6 else "Bicubic"
    move.inputs["X"].default_value = ((box[0] + box[2]) / 2 - 0.5) * res_x
    move.inputs["Y"].default_value = ((box[1] + box[3]) / 2 - 0.5) * res_y


@persistent
def on_render_start(scene, *_):
    if "fs_thumb_prev" in scene:
        fit_logo_nodes(scene)


PREVIEW_BG, PREVIEW_LOGO = "FS Thumb Preview Background", "FS Thumb Preview Logo"


def preview_material(name, img, see_through):
    """Shows the picture as pure light (unaffected by the scene's lights), with its transparency for the logo."""
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    tex = nodes.new("ShaderNodeTexImage"); tex.image = img; tex.extension = "CLIP"
    emit = nodes.new("ShaderNodeEmission")
    out = nodes.new("ShaderNodeOutputMaterial")
    links.new(tex.outputs["Color"], emit.inputs["Color"])
    if see_through:
        clear = nodes.new("ShaderNodeBsdfTransparent")
        mix = nodes.new("ShaderNodeMixShader")
        links.new(tex.outputs["Alpha"], mix.inputs["Fac"])
        links.new(clear.outputs["BSDF"], mix.inputs[1])
        links.new(emit.outputs["Emission"], mix.inputs[2])
        links.new(mix.outputs["Shader"], out.inputs["Surface"])
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
    else:
        links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def preview_plane(scene, cam, name, img, corners, see_through):
    """A flat picture fixed to the camera (corners in camera space: bottom-left, bottom-right, top-right, top-left).
    3D view only: hidden from the final render, which gets the untouched picture from the compositor instead."""
    ob = bpy.data.objects.get(name)
    if ob is None:
        ob = bpy.data.objects.new(name, bpy.data.meshes.new(name))
        studio_collection(scene).objects.link(ob)
    me = ob.data
    me.clear_geometry()
    me.from_pydata([tuple(c) for c in corners], [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new(name="UVMap") if not me.uv_layers else me.uv_layers[0]
    for loop, co in zip(uv.data, ((0, 0), (1, 0), (1, 1), (0, 1))):
        loop.uv = co
    me.materials.clear()
    me.materials.append(preview_material(name, img, see_through))
    ob.parent = cam
    ob.matrix_parent_inverse.identity()
    ob.location, ob.rotation_euler, ob.scale = (0, 0, 0), (0, 0, 0), (1, 1, 1)
    ob.hide_render, ob.hide_viewport, ob.hide_select = True, False, True
    for attr in ("visible_shadow", "visible_diffuse", "visible_glossy", "visible_transmission", "visible_volume_scatter"):
        if hasattr(ob, attr):
            setattr(ob, attr, False)   # no shadows or light spill on the character in the 3D view
    return ob


def thumb_preview(scene, cam, bg_img, logo_img, logo_box, char_dist):
    """Background far behind the character (filling the frame like the final picture), logo just in front of the camera."""
    frame = [v / -v.z for v in cam.data.view_frame(scene=scene)]   # top-right, bottom-right, bottom-left, top-left at depth 1
    x0, x1 = frame[2].x, frame[0].x
    y0, y1 = frame[2].y, frame[0].y
    if bg_img is not None and bg_img.size[1]:
        depth = max(30.0, char_dist * 8)
        cam.data.clip_end = max(cam.data.clip_end, depth * 1.5)
        cx, cy, fw, fh = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
        aspect = bg_img.size[0] / bg_img.size[1]
        w, h = (fh * aspect, fh) if aspect > fw / fh else (fw, fw / aspect)   # fill the frame, crop the overflow
        corners = [Vector(((cx + sx * w / 2) * depth, (cy + sy * h / 2) * depth, -depth))
                   for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        preview_plane(scene, cam, PREVIEW_BG, bg_img, corners, False)
    if logo_img is not None and logo_box is not None:
        depth = max(cam.data.clip_start * 3, 0.05)
        corners = [Vector(((x0 + u * (x1 - x0)) * depth, (y0 + v * (y1 - y0)) * depth, -depth))
                   for u, v in ((logo_box[0], logo_box[1]), (logo_box[2], logo_box[1]), (logo_box[2], logo_box[3]), (logo_box[0], logo_box[3]))]
        preview_plane(scene, cam, PREVIEW_LOGO, logo_img, corners, True)
    for name, used in ((PREVIEW_BG, bg_img), (PREVIEW_LOGO, logo_img if logo_box else None)):
        ob = bpy.data.objects.get(name)
        if ob and used is None:
            ob.hide_viewport = True


def thumb_enter(scene):
    """Saves everything thumbnail mode changes, so 'Exit' puts the scene back exactly."""
    if "fs_thumb_prev" in scene:
        return
    vs, render = scene.view_settings, scene.render
    group = getattr(scene, "compositing_node_group", None)
    cam = scene.camera
    prev = {"view": vs.view_transform, "look": vs.look, "exposure": vs.exposure, "gamma": vs.gamma,
            "curves": vs.use_curve_mapping, "dither": render.dither_intensity, "group": group.name if group else "",
            "use_comp": render.use_compositing, "res": [render.resolution_x, render.resolution_y, render.resolution_percentage],
            "transparent": scene.fs_transparent, "shift": [cam.data.shift_x, cam.data.shift_y] if cam else [0, 0],
            "lens": cam.data.lens if cam else 50, "hidden_lights": [],
            "device": getattr(render, "compositor_device", "")}
    if prev["device"]:
        render.compositor_device = "CPU"   # the GPU compositor can behave differently in the app than in a test run
    for ob in scene.objects:   # only the thumbnail lights light the character
        if ob.type == "LIGHT" and ob.name not in THUMB_LIGHTS and not ob.hide_render:
            ob.hide_render = True
            prev["hidden_lights"].append(ob.name)
    scene["fs_thumb_prev"] = json.dumps(prev)
    scene.fs_transparent = True          # character only (backdrops and scenery hidden), transparent film
    for attr, value in (("view_transform", "Standard"), ("look", "None")):
        try:
            setattr(vs, attr, value)
        except TypeError:
            pass
    vs.exposure, vs.gamma, vs.use_curve_mapping = 0.0, 1.0, False
    render.dither_intensity = 0.0        # dither noise would change the background's pixels


def thumb_exit(scene):
    prev = json.loads(scene.get("fs_thumb_prev", "{}"))
    if not prev:
        return
    vs, render = scene.view_settings, scene.render
    for attr in ("view", "look"):
        try:
            setattr(vs, {"view": "view_transform", "look": "look"}[attr], prev[attr])
        except TypeError:
            pass
    vs.exposure, vs.gamma, vs.use_curve_mapping = prev["exposure"], prev["gamma"], prev["curves"]
    render.dither_intensity = prev["dither"]
    render.resolution_x, render.resolution_y, render.resolution_percentage = prev["res"]
    if hasattr(scene, "compositing_node_group"):
        scene.compositing_node_group = bpy.data.node_groups.get(prev["group"]) if prev["group"] else None
    render.use_compositing = prev["use_comp"]
    if scene.camera:
        scene.camera.data.shift_x, scene.camera.data.shift_y = prev["shift"]
        scene.camera.data.lens = prev["lens"]
    for name in prev["hidden_lights"]:
        if name in scene.objects:
            scene.objects[name].hide_render = False
    for name in THUMB_LIGHTS + (PREVIEW_BG, PREVIEW_LOGO):
        ob = bpy.data.objects.get(name)
        if ob:
            ob.hide_render = ob.hide_viewport = True
    if prev.get("device"):
        render.compositor_device = prev["device"]
    scene.fs_transparent = prev["transparent"]
    del scene["fs_thumb_prev"]
    restore_world(scene)


def logo_check(img):
    """Problems with the logo picture against Epic's rules (it is never changed, only checked)."""
    problems = []
    if tuple(img.size) != (1440, 608):
        problems.append(f"size is {img.size[0]}x{img.size[1]}, Epic needs 1440x608")
    if img.file_format != "PNG":   # the real format, so a file without ".png" in its name still counts
        problems.append(f"it is {img.file_format}, Epic needs a PNG")
    if img.channels < 4 or img.depth not in (32, 64, 128):
        problems.append("it has no transparency (alpha)")
    return problems


THUMB_DEFAULT_LAYOUT = {"PORTRAIT": ("BOTTOM", 0.84), "LANDSCAPE": ("LEFT", 0.42)}


def setup_thumbnail(context, arm, key, place, share, hand=None):
    """Size, lights from the background, camera framing so nothing of the character is cut.
    With `hand`: the owner's camera as-is for the size it was set in; the other size gets the same angle and the
    character at the same place relative to its free area (still whole)."""
    scene = context.scene
    _, res_x, res_y = THUMB_SIZES[key]
    bg, logo = load_picture(scene.fs_thumb_bg), load_picture(scene.fs_thumb_logo)
    thumb_enter(scene)
    render = scene.render
    render.resolution_x, render.resolution_y, render.resolution_percentage = res_x, res_y, 100
    cam = ensure_camera(scene)
    logo_box, char_box = thumb_layout(key, place, share, logo.size[0] / logo.size[1] if logo else 1440 / 608)
    if logo is None:
        logo_box, char_box = None, (0.04, THUMB_SAFE, 0.96, 1 - THUMB_SAFE)
    # Character place: left/right part of its area, so what is in the middle of the background stays visible
    if scene.fs_thumb_char_place != "CENTER":
        x0, y0, x1, y1 = char_box
        bust = scene.fs_thumb_shot == "BUST"
        part = (x1 - x0) * (0.55 if bust else 0.42)
        over = part * 0.3 if bust else 0.0   # a bust may run off the outer edge a little (far shoulder), like a close-up
        char_box = (x0 - over, y0, x0 + part, y1) if scene.fs_thumb_char_place == "LEFT" else (x1 - part, y0, x1 + over, y1)
    # Character size: above 100% the character grows from its head line down (the legs may go past the bottom edge)
    grow = scene.fs_thumb_char_size
    if grow > 1.0:
        x0, y0, x1, y1 = char_box
        cx, half = (x0 + x1) / 2, (x1 - x0) * grow / 2
        char_box = (cx - half, y1 - (y1 - y0) * grow, cx + half, y1)
    _, yaw, low = CAMERA_ANGLES[scene.fs_cam_angle]
    forward = (arm.matrix_world.to_3x3() @ Vector(FWD)).normalized()
    side = (arm.matrix_world.to_3x3() @ Vector(OUT)).normalized()
    direction = forward * math.cos(math.radians(yaw)) + side * math.sin(math.radians(yaw))
    if low:
        direction = (direction + Vector((0, 0, -0.45))).normalized()
    pts = character_points(scene)
    if pts is None:
        return None, "No character mesh found"
    if hand and hand["view"]["key"] == key:   # the owner's own framing, untouched
        cam.data.sensor_fit, cam.data.lens = "AUTO", hand["lens"]
        cam.data.shift_x, cam.data.shift_y = hand["shift"]
        cam.matrix_world = Matrix(hand["matrix"])
        context.view_layer.update()
        fitted = box_on_screen(cam, pts, res_x, res_y)
    else:
        if hand:   # same place relative to the free area as in the owner's framing, same camera angle
            (f0, f1, f2, f3), (c0, c1, c2, c3) = hand["on_screen"], hand["char_box"]
            cw, ch = max(c2 - c0, 1e-3), max(c3 - c1, 1e-3)
            o0, o1, o2, o3 = char_box
            ow, oh = o2 - o0, o3 - o1
            char_box = (max(0.0, o0 + (f0 - c0) / cw * ow), max(0.0, o1 + (f1 - c1) / ch * oh),
                        min(1.0, o0 + (f2 - c0) / cw * ow), min(1.0, o1 + (f3 - c1) / ch * oh))
            direction = Matrix(hand["matrix"]).to_3x3() @ Vector((0, 0, 1))
        fit_pts = pts
        if scene.fs_thumb_shot == "BUST":   # bust up: fit chest and up, the rest runs off the bottom
            centre, height = shot_frame(arm, "BUST")
            upper = pts[pts[:, 2] >= centre.z - height / 2]
            fit_pts = upper if len(upper) > 10 else pts
        fitted = frame_into(cam, fit_pts, char_box, res_x, res_y, direction.normalized())
    if bg is not None:
        thumb_lighting(scene, arm, cam, background_light(bg))
    thumb_compositor(scene, bg, logo, logo_box, res_x, res_y, with_logo=True)
    char_dist = (cam.matrix_world.translation - Vector(pts.mean(0).tolist())).length
    thumb_preview(scene, cam, bg, logo, logo_box, char_dist)
    scene["fs_thumb_info"] = json.dumps({"char_box": char_box, "logo_box": logo_box, "fitted": fitted})
    return fitted, None


# Keep the thumbnail framing live: when the character's pose or position changes, re-frame once it settles

THUMB_STATE = {"busy": False, "last_change": 0.0, "shape": None, "cam": None}


def framing_signature(scene, arm):
    """Camera (place, lens, shift) and character object place, 1 mm steps: what our framing set, so a hand move shows."""
    cam = scene.camera
    if cam is None or arm is None:
        return None
    return tuple(round(v, 3) for ob in (cam, arm) for row in ob.matrix_world for v in row) + \
        (round(cam.data.lens, 2), round(cam.data.shift_x, 4), round(cam.data.shift_y, 4))


def box_on_screen(cam, pts, res_x, res_y):
    """(x0, y0, x1, y1), 0..1 with y up: where the character lands in the picture through `cam` (lens shift included)."""
    data = cam.data
    tan_long = data.sensor_width / 2 / data.lens
    tan_x, tan_y = (tan_long, tan_long * res_y / res_x) if res_x >= res_y else (tan_long * res_x / res_y, tan_long)
    r = np.array(cam.matrix_world.to_3x3(), dtype=np.float64)
    local = (pts - np.array(cam.matrix_world.translation)) @ r
    depth = np.maximum(-local[:, 2], 1e-4)
    longest = max(res_x, res_y)
    u = 0.5 + local[:, 0] / depth / (2 * tan_x) - data.shift_x * longest / res_x
    v = 0.5 + local[:, 1] / depth / (2 * tan_y) - data.shift_y * longest / res_y
    return float(u.min()), float(v.min()), float(u.max()), float(v.max())


def hand_framing(scene):
    """The owner's own camera and character place ('Follow' turned off by a hand move), or None."""
    cam = scene.camera
    if "fs_thumb_prev" not in scene or scene.fs_thumb_follow or cam is None:
        return None
    pts = character_points(scene)
    if pts is None:
        return None
    view = json.loads(scene.get("fs_thumb_view", "{}")) or thumb_view_from_panel(scene)
    _, res_x, res_y = THUMB_SIZES[view["key"]]
    char_box = json.loads(scene.get("fs_thumb_info", "{}")).get("char_box") or (0.04, THUMB_SAFE, 0.96, 1 - THUMB_SAFE)
    return {"view": view, "matrix": [list(row) for row in cam.matrix_world], "lens": cam.data.lens,
            "shift": (cam.data.shift_x, cam.data.shift_y), "char_box": char_box,
            "on_screen": box_on_screen(cam, pts, res_x, res_y)}


def framed_by_hand(scene, arm):
    """True when the camera or the character object was moved since our last framing (pose changes don't count)."""
    return THUMB_STATE["cam"] is not None and framing_signature(scene, arm) != THUMB_STATE["cam"]


def char_size_changed(self, context):
    if "fs_thumb_prev" in self and self.fs_thumb_follow and not THUMB_STATE["busy"]:   # show the new size right away
        THUMB_STATE["shape"] = None
        THUMB_STATE["last_change"] = time.monotonic()
        if not bpy.app.timers.is_registered(refit_thumbnail):
            bpy.app.timers.register(refit_thumbnail, first_interval=0.4)


def follow_toggled(self, context):
    if self.fs_thumb_follow and "fs_thumb_prev" in self and not THUMB_STATE["busy"]:   # turned back on: frame to the character right away
        THUMB_STATE["shape"] = None
        THUMB_STATE["cam"] = None   # the hand-set camera/character place is not a new hand move
        THUMB_STATE["last_change"] = 0.0
        if not bpy.app.timers.is_registered(refit_thumbnail):
            bpy.app.timers.register(refit_thumbnail, first_interval=0.1)


def thumb_view_from_panel(scene):
    """The size shown after OK: the panel's size (landscape when 'Logo' is chosen) with its logo place/width."""
    key = scene.fs_thumb_size if scene.fs_thumb_size in THUMB_DEFAULT_LAYOUT else "LANDSCAPE"
    place, share = (scene.fs_thumb_logo_place, scene.fs_thumb_logo_share) if key == scene.fs_thumb_size \
        else THUMB_DEFAULT_LAYOUT[key]
    return {"key": key, "place": place, "share": share}


def character_shape(pts):
    """Rough size and place of the character (1 cm steps): small physics wobble doesn't count as a change."""
    return tuple(np.round(np.concatenate([pts.min(0), pts.max(0)]), 2).tolist())


@persistent
def on_scene_change(scene, depsgraph):
    if THUMB_STATE["busy"] or "fs_thumb_prev" not in scene or not scene.fs_thumb_follow:
        return
    # the owner moved the camera or the character by hand: keep their framing, stop following the character
    if framed_by_hand(scene, studio_target(scene, bpy.context)):
        scene.fs_thumb_follow = False
        return
    moved = any(isinstance(u.id, bpy.types.Object) and u.id.original.type == "ARMATURE" and META_KEY in u.id.original.keys()
                for u in depsgraph.updates)
    if not moved:
        return
    THUMB_STATE["last_change"] = time.monotonic()
    if not bpy.app.timers.is_registered(refit_thumbnail):
        bpy.app.timers.register(refit_thumbnail, first_interval=0.4)


def refit_thumbnail():
    """Timer: once nothing has moved for 0.4 s, frame the camera, lights and 3D preview to the new pose/position."""
    if time.monotonic() - THUMB_STATE["last_change"] < 0.35:
        return 0.2   # still being posed: look again shortly
    context = bpy.context
    scene = context.scene
    if THUMB_STATE["busy"] or "fs_thumb_prev" not in scene or not scene.fs_thumb_follow:
        return None
    arm = studio_target(scene, context)
    if framed_by_hand(scene, arm):
        scene.fs_thumb_follow = False   # moved by hand while we were waiting
        return None
    pts = character_points(scene)
    if arm is None or pts is None:
        return None
    shape = character_shape(pts)
    if shape == THUMB_STATE["shape"]:
        return None
    # files left in thumbnail mode by an older version have no stored view: take it from the panel
    view = json.loads(scene.get("fs_thumb_view", "{}")) or thumb_view_from_panel(scene)
    THUMB_STATE["busy"] = True
    try:
        setup_thumbnail(context, arm, view["key"], view["place"], view["share"])
        THUMB_STATE["shape"] = shape
        context.view_layer.update()
        THUMB_STATE["cam"] = framing_signature(scene, arm)
    finally:
        THUMB_STATE["busy"] = False
    return None


def thumb_folder(scene):
    if scene.fs_thumb_dir.startswith("//") and not bpy.data.filepath:   # unsaved file: no folder to be relative to
        folder = os.path.join(os.path.expanduser("~"), "Documents", "UEFN_Thumbnails")
    else:
        folder = bpy.path.abspath(scene.fs_thumb_dir)
    os.makedirs(folder, exist_ok=True)
    return folder


def render_to(scene, path):
    """F12 + save. Returns the share of see-through pixels: > 0 means the background was not composited in."""
    bpy.ops.render.render()
    bpy.data.images["Render Result"].save_render(path)
    check = bpy.data.images.load(path, check_existing=False)
    w, h = check.size
    px = np.empty(w * h * 4, dtype=np.float32)
    check.pixels.foreach_get(px)
    bpy.data.images.remove(check)
    return float((px[3::4] < 0.99).mean())


def save_logo_canvas(logo, path, size=(1440, 608)):
    """Logo-only file at Epic's size: the logo is fitted inside 1440x608 (same proportions, colours untouched) with
    transparent space around it. A logo already 1440x608 PNG is copied byte for byte."""
    if tuple(logo.size) == size and logo.file_format == "PNG":
        shutil.copyfile(bpy.path.abspath(logo.filepath), path)
        return "copied as it is"
    w, h = logo.size
    src = np.empty(w * h * 4, dtype=np.float32)
    logo.pixels.foreach_get(src)
    src = src.reshape(h, w, 4)
    k = min(size[0] / w, size[1] / h)
    nw, nh = max(1, round(w * k)), max(1, round(h * k))
    # bilinear resample on premultiplied colour, so edges don't pick up dark fringes
    pre = src.copy()
    pre[..., :3] *= pre[..., 3:4]
    ys = (np.arange(nh) + 0.5) / k - 0.5
    xs = (np.arange(nw) + 0.5) / k - 0.5
    y0 = np.clip(np.floor(ys).astype(int), 0, h - 1); y1 = np.clip(y0 + 1, 0, h - 1); fy = np.clip(ys - y0, 0, 1)[:, None, None]
    x0 = np.clip(np.floor(xs).astype(int), 0, w - 1); x1 = np.clip(x0 + 1, 0, w - 1); fx = np.clip(xs - x0, 0, 1)[None, :, None]
    top = pre[y0][:, x0] * (1 - fx) + pre[y0][:, x1] * fx
    bottom = pre[y1][:, x0] * (1 - fx) + pre[y1][:, x1] * fx
    out = top * (1 - fy) + bottom * fy
    alpha = out[..., 3:4]
    out[..., :3] = np.where(alpha > 1e-6, out[..., :3] / np.maximum(alpha, 1e-6), 0)
    canvas = np.zeros((size[1], size[0], 4), dtype=np.float32)
    ox, oy = (size[0] - nw) // 2, (size[1] - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = out
    img = bpy.data.images.new("FS logo 1440x608", size[0], size[1], alpha=True)
    img.pixels.foreach_set(canvas.ravel())
    img.filepath_raw, img.file_format = path, "PNG"
    img.save()
    bpy.data.images.remove(img)
    return f"fitted from {w}x{h} to {nw}x{nh} inside 1440x608"


def make_all_thumbnails(context, arm, hand=None):
    """Portrait and landscape, each with logo and art-only, plus the logo-only file. Returns (saved paths, notes).
    `hand` (from hand_framing) keeps the owner's own camera for the size they set it in and copies it to the other."""
    scene = context.scene
    folder = thumb_folder(scene)
    logo = load_picture(scene.fs_thumb_logo)
    settings = scene.render.image_settings
    old = (settings.file_format, settings.color_mode, settings.color_depth)
    settings.file_format, settings.color_mode, settings.color_depth = "PNG", "RGBA", "8"
    saved, notes = [], []
    try:
        for key in ("PORTRAIT", "LANDSCAPE"):
            place, share = (scene.fs_thumb_logo_place, scene.fs_thumb_logo_share) if key == scene.fs_thumb_size \
                else THUMB_DEFAULT_LAYOUT[key]
            fitted, error = setup_thumbnail(context, arm, key, place, share, hand)
            if error:
                return saved, [error]
            if hand and (min(fitted) < -0.002 or max(fitted) > 1.002):   # the owner's own framing cuts the character
                notes.append(f"{key.lower()}: the character is cut off by your camera framing")
            _, w, h = THUMB_SIZES[key]
            group = bpy.data.node_groups.get(THUMB_GROUP)
            logo_over = group.nodes.get("FS logo over") if group else None
            for suffix, factor in (("with_logo", 1.0), ("art_only", 0.0)):
                if logo_over is None and suffix == "with_logo":
                    continue
                if logo_over is not None:
                    logo_over.inputs["Factor"].default_value = factor
                path = os.path.join(folder, f"thumbnail_{key.lower()}_{w}x{h}_{suffix}.png")
                see_through = render_to(scene, path)
                saved.append(path)
                if see_through > 0.05:   # a missing background leaves most of the picture see-through
                    notes.append(f"{os.path.basename(path)}: {see_through:.0%} transparent - the background was NOT composited")
            if logo_over is not None:
                logo_over.inputs["Factor"].default_value = 1.0
        if logo is not None:
            path = os.path.join(folder, "island_logo_1440x608.png")
            notes.append("logo " + save_logo_canvas(logo, path))
            saved.append(path)
    finally:
        settings.file_format, settings.color_mode, settings.color_depth = old
    return saved, notes


# Operators

class FS_OT_build(bpy.types.Operator):
    bl_idname = "face_sliders.build"
    bl_label = "Build sliders"
    bl_description = "Create sliders, joint rings, IK handles and physics setup for the selected character"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = find_armature(context)
        if arm is None:
            self.report({"ERROR"}, "Select the character (armature or its mesh) first")
            return {"CANCELLED"}
        n = build_rig(arm)
        if n == 0:
            self.report({"WARNING"}, "No matching Fortnite bones (FACIAL_*, upperarm_l...) found")
            return {"CANCELLED"}
        self.report({"INFO"}, f"{n} sliders created on {arm.name}")
        return {"FINISHED"}


class FS_OT_upgrade(bpy.types.Operator):
    bl_idname = "face_sliders.upgrade"
    bl_label = "Update rig to this version"
    bl_description = "Rebuild the rig with the installed add-on version, keeping the slider values"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = find_armature(context)
        if not is_built(arm):
            return {"CANCELLED"}
        upgrade_rig(arm)
        self.report({"INFO"}, f"Rig updated to v{RIG_VERSION}")
        return {"FINISHED"}


class FS_OT_remove(bpy.types.Operator):
    bl_idname = "face_sliders.remove"
    bl_label = "Remove sliders"
    bl_description = "Delete sliders, handles, rings and drivers, and put the bones back to rest"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = find_armature(context)
        if is_built(arm):
            remove_rig(arm)
        return {"FINISHED"}


class FS_OT_reset(bpy.types.Operator):
    bl_idname = "face_sliders.reset"
    bl_label = "Reset"
    bl_description = "Set sliders back to 0 (all, or one group)"
    bl_options = {"REGISTER", "UNDO"}

    group: bpy.props.StringProperty(default="")

    def execute(self, context):
        arm = find_armature(context)
        if is_built(arm):
            set_values(arm, {}, {self.group} if self.group else None)
        return {"FINISHED"}


class FS_OT_apply(bpy.types.Operator):
    bl_idname = "face_sliders.apply"
    bl_label = "Apply"
    bl_description = "Apply this face or pose"
    bl_options = {"REGISTER", "UNDO"}

    kind: bpy.props.EnumProperty(items=[("FACE", "Face", ""), ("POSE", "Pose", ""), ("GESTURE", "Gesture", ""),
                                        ("USER", "Saved", "")])
    name: bpy.props.StringProperty()

    def execute(self, context):
        arm = find_armature(context)
        if not is_built(arm):
            return {"CANCELLED"}
        if self.kind == "FACE":
            # Neutral also straightens the head, since some faces (Kiss) tilt it
            groups = set(FACE_GROUPS) | ({"Head"} if not self.name else set())
            set_values(arm, FACE_PRESETS.get(self.name, {}), groups)
        elif self.kind == "POSE":
            set_values(arm, POSE_PRESETS.get(self.name, {}), set(BODY_GROUPS))
        elif self.kind == "GESTURE":
            set_values(arm, GESTURE_PRESETS.get(self.name, {}))
        else:
            set_values(arm, user_presets(arm).get(self.name, {}))
        return {"FINISHED"}


class FS_OT_save(bpy.types.Operator):
    bl_idname = "face_sliders.save"
    bl_label = "Save current"
    bl_description = "Save all current slider values under a name (stored in this .blend)"
    bl_options = {"REGISTER", "UNDO"}

    name: bpy.props.StringProperty(name="Name", default="My pose")

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        arm = find_armature(context)
        if not is_built(arm):
            return {"CANCELLED"}
        presets = user_presets(arm)
        presets[self.name] = current_values(arm)
        arm[PRESET_KEY] = json.dumps(presets)
        return {"FINISHED"}


class FS_OT_delete_saved(bpy.types.Operator):
    bl_idname = "face_sliders.delete_saved"
    bl_label = "Delete saved"
    bl_description = "Delete this saved preset"
    bl_options = {"REGISTER", "UNDO"}

    name: bpy.props.StringProperty()

    def execute(self, context):
        arm = find_armature(context)
        presets = user_presets(arm)
        presets.pop(self.name, None)
        arm[PRESET_KEY] = json.dumps(presets)
        return {"FINISHED"}


class FS_OT_snap_ik(bpy.types.Operator):
    bl_idname = "face_sliders.snap_ik"
    bl_label = "Snap handle"
    bl_description = "Move this limb's IK handle to where the hand/foot is now"
    bl_options = {"REGISTER", "UNDO"}

    limb: bpy.props.StringProperty()
    side: bpy.props.StringProperty()

    def execute(self, context):
        arm = find_armature(context)
        end = LIMBS[self.limb][2].replace("{s}", self.side)
        handle = arm.pose.bones.get(f"IK_{self.limb}_{self.side}")
        if handle is None:
            return {"CANCELLED"}
        handle.matrix = arm.pose.bones[end].matrix.copy()
        return {"FINISHED"}


class FS_OT_settle(bpy.types.Operator):
    bl_idname = "face_sliders.settle"
    bl_label = "Settle"
    bl_description = "Run the jiggle physics until hair and cloth come to rest in the current pose"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = find_armature(context)
        if not is_built(arm):
            return {"CANCELLED"}
        context.view_layer.update()
        physics_step(arm, 240)
        return {"FINISHED"}


def look_through_camera(context, lock):
    space = context.space_data
    if space and space.type == "VIEW_3D":
        space.region_3d.view_perspective = "CAMERA"
        space.lock_camera = lock


class FS_OT_camera(bpy.types.Operator):
    bl_idname = "face_sliders.camera"
    bl_label = "Render camera"
    bl_description = "Frame the character with the render camera (adds lights if the scene has none). Then press F12"
    bl_options = {"REGISTER", "UNDO"}

    shot: bpy.props.EnumProperty(items=[(k, v[0], "") for k, v in CAMERA_SHOTS.items()], default="FULL")

    def execute(self, context):
        arm = find_armature(context)
        if arm is None:
            return {"CANCELLED"}
        add_render_camera(context, arm, self.shot, context.scene.fs_cam_angle)
        update_studio(context.scene, context)
        look_through_camera(context, lock=False)
        return {"FINISHED"}


class FS_OT_free_camera(bpy.types.Operator):
    bl_idname = "face_sliders.free_camera"
    bl_label = "Free camera"
    bl_description = ("Put the render camera where you are looking now; while 'Move camera with view' is on, "
                      "orbiting, zooming and panning move the camera")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.space_data is not None and context.space_data.type == "VIEW_3D"

    def execute(self, context):
        ensure_camera(context.scene)
        space = context.space_data
        if space.region_3d.view_perspective != "CAMERA":
            bpy.ops.view3d.camera_to_view()
        look_through_camera(context, lock=True)
        return {"FINISHED"}


class FS_OT_thumb_ok(bpy.types.Operator):
    bl_idname = "face_sliders.thumb_ok"
    bl_label = "OK"
    bl_description = ("Make and save every UEFN picture: portrait 1440x1920 and landscape 1920x1080 (each with logo and "
                      "art-only) and the transparent logo 1440x608. The character is lit like the background and "
                      "framed so nothing is cut")
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene = context.scene
        arm = studio_target(scene, context)
        if arm is None:
            self.report({"ERROR"}, "Select the character first")
            return {"CANCELLED"}
        if load_picture(scene.fs_thumb_bg) is None:
            self.report({"ERROR"}, "Choose the background picture first")
            return {"CANCELLED"}
        THUMB_STATE["busy"] = True   # our own renders and camera moves must not trigger the live re-framing
        try:
            hand = hand_framing(scene)   # camera/character placed by hand: the saved pictures use it too
            saved, notes = make_all_thumbnails(context, arm, hand)
            # leave the chosen size set up, so the 3D view and F12 show it (kept up to date by refit_thumbnail)
            view = hand["view"] if hand else thumb_view_from_panel(scene)
            setup_thumbnail(context, arm, view["key"], view["place"], view["share"], hand)
            scene["fs_thumb_view"] = json.dumps(view)
            pts = character_points(scene)
            THUMB_STATE["shape"] = character_shape(pts) if pts is not None else None
            if hand is None:
                scene.fs_thumb_follow = True
            context.view_layer.update()
            THUMB_STATE["cam"] = framing_signature(scene, arm)
        finally:
            THUMB_STATE["busy"] = False
        look_through_camera(context, lock=False)
        problems = [n for n in notes if "NOT" in n]
        folder = os.path.dirname(saved[0]) if saved else thumb_folder(scene)
        self.report({"WARNING"} if problems else {"INFO"},
                    f"Saved {len(saved)} files in {folder}" + ("; " + "; ".join(notes) if notes else ""))
        print("[Face Rig Sliders] thumbnails:", *saved, *notes, sep="\n  ")
        return {"FINISHED"}


class FS_OT_thumb_exit(bpy.types.Operator):
    bl_idname = "face_sliders.thumb_exit"
    bl_label = "Exit thumbnail"
    bl_description = "Put the scene back as it was before OK (lights, colour settings, size, camera)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        thumb_exit(context.scene)
        return {"FINISHED"}


def on_thumb_size(scene, context):
    """Sensible logo place and width for each orientation."""
    if scene.fs_thumb_size == "PORTRAIT":
        scene.fs_thumb_logo_place, scene.fs_thumb_logo_share = "BOTTOM", 0.84
    elif scene.fs_thumb_size == "LANDSCAPE":
        scene.fs_thumb_logo_place, scene.fs_thumb_logo_share = "LEFT", 0.42


class FS_OT_help(bpy.types.Operator):
    bl_idname = "face_sliders.help"
    bl_label = "How to use"
    bl_description = "Show the instructions in a Text Editor"

    def execute(self, context):
        txt = ensure_readme()
        area = next((a for a in context.screen.areas if a.type == "TEXT_EDITOR"), None)
        if area is None:
            bpy.ops.wm.window_new()
            area = context.window_manager.windows[-1].screen.areas[0]
            area.type = "TEXT_EDITOR"
        area.spaces.active.text = txt
        return {"FINISHED"}


# Sidebar panel

class FS_PT_panel(bpy.types.Panel):
    bl_label = "Face Rig Sliders"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Face Sliders"

    def draw(self, context):
        layout = self.layout
        arm = find_armature(context)
        if arm is None:
            layout.label(text="Select a character", icon="INFO")
            return
        if not is_built(arm):
            bones = arm.data.bones
            n = sum(1 for b in bones if b.name.startswith("FACIAL_"))
            if n:
                layout.label(text=f"{arm.name}: {n} face bones")
            elif "L_eye" in bones:
                layout.label(text=f"{arm.name}: older face rig ({sum(b.name[:2] in ('L_', 'R_', 'C_') for b in bones)} bones)")
            else:
                layout.label(text=f"{arm.name}: no face bones (body only)")
            layout.operator(FS_OT_build.bl_idname, icon="ARMATURE_DATA")
            layout.operator(FS_OT_help.bl_idname, icon="QUESTION")
            return

        if rig_version(arm) < RIG_VERSION:
            box = layout.box()
            box.alert = True
            box.label(text=f"This rig was built with v{rig_version(arm)}", icon="ERROR")
            box.operator(FS_OT_upgrade.bl_idname, icon="FILE_REFRESH")
        layout.row().prop(context.scene, "fs_tab", expand=True)
        if context.scene.fs_tab == "SHELF":
            self.draw_shelf(layout, arm)
        else:
            self.draw_pose(layout, arm)

    def draw_shelf(self, layout, arm):
        context = bpy.context
        header, body = layout.panel("fs_camera", default_closed=False)
        header.label(text="Camera", icon="CAMERA_DATA")
        header.operator(FS_OT_help.bl_idname, text="", icon="QUESTION", emboss=False)
        if body:
            body.row(align=True).prop(context.scene, "fs_cam_angle", expand=True)
            body.row(align=True).prop(context.scene, "fs_cam_size", expand=True)
            grid = body.grid_flow(columns=2, align=True)
            for key, (label, *_rest) in CAMERA_SHOTS.items():
                grid.operator(FS_OT_camera.bl_idname, text=label).shot = key
            row = body.row(align=True)
            row.operator(FS_OT_free_camera.bl_idname, icon="VIEW_CAMERA")
            space = context.space_data
            if space and space.type == "VIEW_3D":
                row.prop(space, "lock_camera", text="Move camera with view", toggle=True)
            body.prop(context.scene, "fs_transparent")

        scene = context.scene
        header, body = layout.panel("fs_studio", default_closed=False)
        header.label(text="Studio", icon="LIGHT_AREA")
        if body:
            grid = body.grid_flow(columns=3, align=True)
            for key in ("NONE", "CYC", "BURST") + SCENERY_MODES:
                grid.prop_enum(scene, "fs_backdrop", key)
            if scene.fs_backdrop in ("CYC", "LINES"):
                body.prop(scene, "fs_backdrop_color", text="Color")
            elif scene.fs_backdrop == "BURST":
                body.prop(scene, "fs_rarity", text="Color")
            elif scene.fs_backdrop in SCENERY_MODES:
                row = body.row(align=True)
                row.operator(FS_OT_randomize.bl_idname, icon="FILE_REFRESH")
                row.prop(scene, "fs_seed", text="Seed")
            body.prop(scene, "fs_dof")
            body.label(text="Lights")
            body.row(align=True).prop(scene, "fs_light", expand=True)
            body.operator(FS_OT_fit_studio.bl_idname, icon="CON_TRACKTO")
            if scene.fs_backdrop == "BURST" and scene.render.engine == "BLENDER_WORKBENCH":
                body.label(text="Use EEVEE or Cycles to see the glow", icon="INFO")

        header, body = layout.panel("fs_thumb", default_closed=False)
        header.label(text="UEFN Thumbnail", icon="IMAGE_DATA")
        if body:
            body.prop(scene, "fs_thumb_bg")
            body.prop(scene, "fs_thumb_logo")
            body.label(text="Layout of (and view after OK):")
            body.row(align=True).prop(scene, "fs_thumb_size", expand=True)
            if scene.fs_thumb_size != "LOGO":
                body.row(align=True).prop(scene, "fs_thumb_logo_place", expand=True)
                body.prop(scene, "fs_thumb_logo_share", slider=True)
                body.row(align=True).prop(scene, "fs_thumb_shot", expand=True)
                body.row(align=True).prop(scene, "fs_thumb_char_place", expand=True)
                body.prop(scene, "fs_thumb_char_size", slider=True)
            body.prop(scene, "fs_thumb_dir")
            row = body.row()
            row.scale_y = 1.4
            row.operator(FS_OT_thumb_ok.bl_idname, text="OK  (make + save all 5)", icon="CHECKMARK")
            if "fs_thumb_prev" in scene:
                body.prop(scene, "fs_thumb_follow", toggle=True, icon="CON_TRACKTO")
                if not scene.fs_thumb_follow:
                    body.label(text="Moved by hand: framing kept (OK uses it)", icon="LOCKED")
                body.operator(FS_OT_thumb_exit.bl_idname, icon="LOOP_BACK")
            col = body.column(align=True)
            col.label(text="Saves: portrait/landscape with logo + art-only,", icon="INFO")
            col.label(text="and the transparent logo 1440x608")

        header, body = layout.panel("fs_faces", default_closed=False)
        header.label(text="Faces")
        if body:
            grid = body.grid_flow(columns=2, align=True)
            grid.operator(FS_OT_apply.bl_idname, text="Neutral").kind = "FACE"
            for name in FACE_PRESETS:
                op = grid.operator(FS_OT_apply.bl_idname, text=name)
                op.kind, op.name = "FACE", name

        header, body = layout.panel("fs_poses", default_closed=False)
        header.label(text="Poses")
        if body:
            grid = body.grid_flow(columns=2, align=True)
            grid.operator(FS_OT_apply.bl_idname, text="Rest").kind = "POSE"
            for name in POSE_PRESETS:
                op = grid.operator(FS_OT_apply.bl_idname, text=name)
                op.kind, op.name = "POSE", name

        header, body = layout.panel("fs_gestures", default_closed=False)
        header.label(text="Gestures")
        if body:
            col = body.column(align=True)
            for name in GESTURE_PRESETS:
                op = col.operator(FS_OT_apply.bl_idname, text=name)
                op.kind, op.name = "GESTURE", name

        header, body = layout.panel("fs_saved", default_closed=False)
        header.label(text="Saved")
        if body:
            body.operator(FS_OT_save.bl_idname, icon="ADD")
            for name in user_presets(arm):
                row = body.row(align=True)
                op = row.operator(FS_OT_apply.bl_idname, text=name)
                op.kind, op.name = "USER", name
                row.operator(FS_OT_delete_saved.bl_idname, text="", icon="X").name = name

    def draw_pose(self, layout, arm):
        row = layout.row(align=True)
        row.operator(FS_OT_reset.bl_idname, text="Reset all", icon="LOOP_BACK").group = ""
        row.operator(FS_OT_build.bl_idname, text="", icon="FILE_REFRESH")
        row.operator(FS_OT_remove.bl_idname, text="", icon="TRASH")

        by_group = {}
        for key, label, group, *_ in all_slider_info():
            if PREFIX + key in arm.keys():
                by_group.setdefault(group, []).append((key, label))
        for group in GROUPS:
            items = by_group.get(group)
            if not items:
                continue
            changed = any(abs(arm[PREFIX + k]) > 1e-4 for k, _ in items)
            header, body = layout.panel(f"fs_group_{group}", default_closed=group != "Eyes")
            header.label(text=group, icon="DOT" if changed else "BLANK1")
            header.operator(FS_OT_reset.bl_idname, text="", icon="LOOP_BACK", emboss=False).group = group
            if not body:
                continue
            limb = {"Arm": "arm", "Leg": "leg"}.get(group.split(" ")[0])
            if limb:
                self.draw_ik_row(body, arm, limb, group[-1].lower())
            col = body.column(align=True)
            for key, label in items:
                col.prop(arm, f'["{PREFIX}{key}"]', text=label, slider=True)

        header, body = layout.panel("fs_physics", default_closed=False)
        header.label(text="Game physics")
        if body:
            body.prop(arm, "fs_live_physics")
            body.operator(FS_OT_settle.bl_idname)
            col = body.column(align=True)
            col.prop(arm, "fs_phys_stiffness", slider=True)
            col.prop(arm, "fs_phys_damping", slider=True)
            col.prop(arm, "fs_phys_gravity", slider=True)

    def draw_ik_row(self, layout, arm, limb, side):
        fk_prop = f"{PREFIX}fk_{limb}_{side}"
        if fk_prop not in arm.keys():
            return
        end = LIMBS[limb][2].replace("{s}", side)
        con = arm.pose.bones[end].constraints.get("FS_IK_COPY")
        ik_on = con is not None and con.influence > 0.5
        row = layout.row(align=True)
        row.label(text="IK (handle)" if ik_on else "FK (sliders)", icon="CON_KINEMATIC" if ik_on else "BONE_DATA")
        row.prop(arm, f'["{fk_prop}"]', text="Force FK", toggle=True)
        op = row.operator(FS_OT_snap_ik.bl_idname, text="", icon="SNAP_ON")
        op.limb, op.side = limb, side


CLASSES = (FS_OT_build, FS_OT_upgrade, FS_OT_remove, FS_OT_reset, FS_OT_apply, FS_OT_save, FS_OT_delete_saved,
           FS_OT_snap_ik, FS_OT_settle, FS_OT_camera, FS_OT_free_camera, FS_OT_fit_studio, FS_OT_randomize,
           FS_OT_thumb_ok, FS_OT_thumb_exit, FS_OT_help, FS_PT_panel)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.fs_tab = bpy.props.EnumProperty(
        items=[("SHELF", "Shelf", "Faces, poses, camera"), ("POSE", "Pose", "Sliders and physics")], default="POSE")
    bpy.types.Scene.fs_cam_angle = bpy.props.EnumProperty(
        name="Camera angle", items=[(k, v[0], "") for k, v in CAMERA_ANGLES.items()], default="THREE_Q")
    bpy.types.Scene.fs_cam_size = bpy.props.EnumProperty(
        name="Camera size", items=[(k, v[0], f"{v[1]} x {v[2]} pixels") for k, v in CAMERA_SIZES.items()],
        default="PORTRAIT", update=on_cam_size)
    bpy.types.Scene.fs_backdrop = bpy.props.EnumProperty(
        name="Backdrop", update=update_studio, default="NONE",
        # fixed numbers (the 5th item): files saved by older versions keep the right choice after themes were removed
        items=[("NONE", "None", "No backdrop", 0, 0),
               ("CYC", "Studio", "Photo studio cyclorama (floor curving into the wall)", 0, 1),
               ("BURST", "Burst", "Fortnite-style glowing background in rarity colours", 0, 2),
               ("HEARTS", "Hearts", "Random floating hearts and sparkles on a pink sky", 0, 4),
               ("FLOWERS", "Roses", "Roses blooming around the character with sparkles (shoujo-manga 'handsome' shot)", 0, 6),
               ("DIAMONDS", "Diamonds", "Floating cut gems and sparkles", 0, 7),
               ("LINES", "Speed lines", "Manga focus lines toward the character (uses Color as the background)", 0, 8)])
    bpy.types.Scene.fs_seed = bpy.props.IntProperty(
        name="Seed", description="Same number = same random layout", default=1, min=0, update=update_studio)
    bpy.types.Scene.fs_dof = bpy.props.BoolProperty(
        name="Blur background", description="Camera focuses on the head and blurs what is behind (EEVEE/Cycles)",
        default=False, update=update_studio)
    bpy.types.Scene.fs_backdrop_color = bpy.props.FloatVectorProperty(
        name="Backdrop color", subtype="COLOR", size=3, min=0.0, max=1.0, default=(0.8, 0.8, 0.8), update=update_studio)
    bpy.types.Scene.fs_rarity = bpy.props.EnumProperty(
        name="Rarity", items=[(k, v[0], "") for k, v in RARITIES.items()], default="LEGENDARY", update=update_studio)
    bpy.types.Scene.fs_light = bpy.props.EnumProperty(
        name="Lights", update=update_studio, default="KEEP",
        items=[("KEEP", "Keep", "Don't touch the lights"), ("SOFT", "Soft", "Three soft boxes, even light"),
               ("DRAMATIC", "Dramatic", "Strong side light and back light, deep shadows"),
               ("NEON", "Neon", "Pink and cyan back lights")])
    bpy.types.Scene.fs_thumb_size = bpy.props.EnumProperty(
        name="UEFN size", default="LANDSCAPE", update=on_thumb_size,
        items=[(k, v[0], f"{v[1]} x {v[2]} pixels (Epic's required size)") for k, v in THUMB_SIZES.items()])
    bpy.types.Scene.fs_thumb_bg = bpy.props.StringProperty(name="Background", subtype="FILE_PATH",
                                                           description="Background picture (used as it is, never edited)")
    bpy.types.Scene.fs_thumb_logo = bpy.props.StringProperty(name="Logo", subtype="FILE_PATH",
                                                             description="Island name logo, 1440x608 transparent PNG (never edited)")
    bpy.types.Scene.fs_thumb_logo_place = bpy.props.EnumProperty(
        name="Logo place", default="LEFT",
        items=[("LEFT", "Left", "Logo lower left, character on the right"), ("RIGHT", "Right", "Logo lower right, character on the left"),
               ("BOTTOM", "Bottom", "Logo at the bottom (above the safe area), character above it"),
               ("TOP", "Top", "Logo at the top (below the safe area), character below it")])
    bpy.types.Scene.fs_thumb_logo_share = bpy.props.FloatProperty(
        name="Logo width", description="Logo width as a share of the picture width", default=0.42, min=0.15, max=0.95, subtype="FACTOR")
    bpy.types.Scene.fs_thumb_dir = bpy.props.StringProperty(name="Save to", subtype="DIR_PATH", default="//UEFN_Thumbnails/")
    bpy.types.Scene.fs_thumb_shot = bpy.props.EnumProperty(
        name="Shot", default="FULL", update=char_size_changed,
        items=[("FULL", "Full body", "The whole character"), ("BUST", "Bust up", "Chest and head fill the area")])
    bpy.types.Scene.fs_thumb_char_place = bpy.props.EnumProperty(
        name="Character place", default="CENTER", update=char_size_changed,
        items=[("LEFT", "Left", "Character on the left, the middle of the background stays visible"),
               ("CENTER", "Center", "Character in the middle of its area"),
               ("RIGHT", "Right", "Character on the right, the middle of the background stays visible")])
    bpy.types.Scene.fs_thumb_char_size = bpy.props.FloatProperty(
        name="Character size", default=1.0, min=1.0, max=2.5, subtype="FACTOR", update=char_size_changed,
        description="1 = the whole character fits. Bigger makes the character larger against the background; the head "
                    "stays inside the top safe line and the legs may go past the bottom edge")
    bpy.types.Scene.fs_thumb_follow = bpy.props.BoolProperty(
        name="Follow the character", default=True, update=follow_toggled,
        description="Re-frame the camera when the pose changes. Turns off by itself when you move the camera or the "
                    "character by hand, so the place you chose in the picture is kept")
    bpy.types.Scene.fs_transparent = bpy.props.BoolProperty(
        name="Transparent (characters only)",
        description="Render only the characters (every rigged character in the scene) on a transparent background, saved as PNG",
        update=on_transparent)
    bpy.types.Object.fs_live_physics = bpy.props.BoolProperty(
        name="Live physics", description="Hair and cloth bones (dyn_*) swing while you pose", update=on_live_toggle)
    bpy.types.Object.fs_phys_stiffness = bpy.props.FloatProperty(name="Stiffness", default=0.12, min=0.01, max=1.0)
    bpy.types.Object.fs_phys_damping = bpy.props.FloatProperty(name="Damping", default=0.85, min=0.0, max=0.99)
    bpy.types.Object.fs_phys_gravity = bpy.props.FloatProperty(name="Gravity", default=0.15, min=0.0, max=2.0)
    if not bpy.app.timers.is_registered(physics_timer):
        bpy.app.timers.register(physics_timer, first_interval=1.0, persistent=True)
    if on_file_loaded not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(on_file_loaded)
    if on_render_start not in bpy.app.handlers.render_init:
        bpy.app.handlers.render_init.append(on_render_start)
    if on_scene_change not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(on_scene_change)


def unregister():
    if on_file_loaded in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(on_file_loaded)
    if on_render_start in bpy.app.handlers.render_init:
        bpy.app.handlers.render_init.remove(on_render_start)
    if on_scene_change in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(on_scene_change)
    if bpy.app.timers.is_registered(refit_thumbnail):
        bpy.app.timers.unregister(refit_thumbnail)
    if bpy.app.timers.is_registered(physics_timer):
        bpy.app.timers.unregister(physics_timer)
    for prop in ("fs_live_physics", "fs_phys_stiffness", "fs_phys_damping", "fs_phys_gravity"):
        delattr(bpy.types.Object, prop)
    del bpy.types.Scene.fs_tab
    del bpy.types.Scene.fs_cam_angle
    del bpy.types.Scene.fs_cam_size
    del bpy.types.Scene.fs_transparent
    for prop in ("fs_backdrop", "fs_backdrop_color", "fs_rarity", "fs_light", "fs_seed", "fs_dof", "fs_thumb_size",
                 "fs_thumb_bg", "fs_thumb_logo", "fs_thumb_logo_place", "fs_thumb_logo_share", "fs_thumb_dir", "fs_thumb_follow", "fs_thumb_char_size", "fs_thumb_shot", "fs_thumb_char_place"):
        delattr(bpy.types.Scene, prop)
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)


if __name__ == "__main__":
    register()
