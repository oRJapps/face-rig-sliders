# Face Rig Sliders

A Blender add-on that turns a Fortnite-style armature (FACIAL_* face bones + Unreal body bones) into a
posable character, and makes UEFN island thumbnails from it.

Blender のアドオンです。フォートナイト形式のボーン（顔の FACIAL_* ボーンと、Unreal の体のボーン）を持つキャラクターを、
スライダーで動かせるようにします。UEFN の島のサムネイルも作れます。

## Features / できること

- Expression, body and finger sliders, built automatically from the bones
  （表情・体・指のスライダーを、ボーンから自動で作る）
- IK hand/foot handles with automatic FK/IK switching, jiggle physics for `dyn_*` bones
  （手足の IK ハンドル、`dyn_*` ボーンの揺れ）
- A preset shelf for expressions, poses and gestures, plus a render camera and studio backdrops
  （表情・ポーズのプリセット、撮影用カメラ、背景）
- Works with FortnitePorting rigs and the older ~20-bone face rig
  （FortnitePorting で取り出したリグと、古い約20ボーンの顔リグに対応）
- **UEFN Thumbnail**: your own background and logo pictures, Epic's sizes (portrait 1440x1920,
  landscape 1920x1080, logo 1440x608), full body or bust up, character on the left/center/right;
  OK saves all 5 pictures. The background and logo pictures are used as they are, never edited.
  （自分の背景とロゴの画像を使い、Epic の決まったサイズで5枚まとめて保存。背景とロゴの画像は加工しない）

## Requirements / 動作環境

- Blender 4.2 or later (tested on Blender 5.2)

## Install / 入れ方

1. Download `face_rig_sliders.py`.
2. Blender: **Edit > Preferences > Add-ons > Install from Disk**, pick the file, then turn it on.
3. In the 3D View press **N** and open the **Face Sliders** tab.

## Notes / 注意

- This repository contains only the add-on code. It does not include any Fortnite characters, models,
  textures or other Epic Games content; use your own.
  （このリポジトリにはアドオンのコードだけが入っています。フォートナイトのキャラやモデルは入っていません）
- Not affiliated with, endorsed or sponsored by Epic Games. Fortnite is a trademark of Epic Games, Inc.
  （Epic Games とは関係ありません。Fortnite は Epic Games, Inc. の商標です）

## License / ライセンス

GPL-2.0-or-later. See [LICENSE](LICENSE).
