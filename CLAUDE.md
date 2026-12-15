# モナちゃん デジタルツイン

ペットの文鳥「モナちゃん」を three.js で 3D 化するプロジェクト。羽のふわふわ(膨らむ、風でめくれる、なでると乱れる)を再現するのが目的。現状は `index.html` 1ファイルで動く試作。

## 現状の構成 (index.html)

- three.js 0.170.0 を jsdelivr から importmap で読み込み。ビルドなし
- 体の形: `model/` のメッシュ。`blender -b -P tools/blender/build_bird.py` (頭・胴・たたんだ翼・尾をサブディビジョンのケージで作り、ボクセルでつないでなめらかにする。形を変えるときは `HEAD` / `TORSO` / `WING` / `TAIL` の制御点を直す。たたんだ翼の下地は `plumage.py`、独立した羽は `wings.py`) → `python3 tools/blender/finish.py` (基準の図を投影したテクスチャ。頭は顔の基準の図 `face-*.png` から投影するので、顔の基準の図を描き直したら作り直す。距離のグリッド `mona-sdf.bin`、目・くちばし・脚の付け根の位置 `mona.json`。基準の図の輪郭は `profiles.py` で測る) の順に作り直す
- ページはメッシュを `GLTFLoader` で読み、頭を `HEAD_GROW` だけ膨らませる (`inflate`。距離のグリッドと目・くちばしの位置も同じ変換で動かす)
- `finish.py` の最後に `rig.py` が骨とウェイトを付け、`feet.py` の脚、指、爪、止まり木との接点も GLB に格納する。翼の下地は描画対象から外し、同じ周囲の頂点を使って脇腹を閉じる。距離グリッドと UV は元の閉じた表面を使い、`--texture-only` でもその面に戻してから塗る
- `wings.py` が片翼につき初列9枚、次列9枚、三列3枚、大雨覆16枚、中雨覆14枚、小雨覆13枚、小翼羽3枚、肩羽7枚を作る。計74枚を片翼1メッシュにまとめ、羽ごとに頂点と羽軸を分ける。`_BED` は翼上の位置と重なりの高さ、`_WEB` は羽軸からの距離、長さ方向の位置、羽の番号。`wingFeathers` が骨に沿って各羽を曲げる。
  - [Ali & Ripley 第10巻 p.125 の Padda 属の記載](https://pahar.in/pahar/Books%20and%20Articles/Indian%20Subcontinent/1999%20Handbook%20of%20Birds%20of%20India%20and%20Pakistan%20Vol%2010%20by%20Ali%20and%20Ripley%20s.pdf#page=140)では最外初列は極小。[近縁のカエデチョウ科4種の換羽調査](https://www.academia.edu/60981711/Trade_offs_between_the_risks_of_predation_and_starvation_in_subtropical_granivorous_finches)と同様、小さな第10羽を除いた9枚を扱う。たたんだ状態で9枚すべてが露出するという意味ではない。[通常は次列の内側に含める三列風切](https://api.pageplace.de/preview/DT0400.9781472977205_A40358216/preview-9781472977205_A40358216.pdf#page=17)は、描画用に3枚を別に重ねた。
- 骨の再生成だけなら `python3 tools/blender/rig.py`。Blender で編集する場合は `blender -b -P tools/blender/rig.py -- 出力先.blend` で同じ GLB からアーマチュア付きのファイルも作れる
- シーングラフは `bird` (ジャンプと向き変え) → `Pelvis` → `Trunk` (`pose`、前傾とぶるぶる) → 首の6節 → `Skull` (`headG`) → 上下のくちばし。首の S 字は `bendNeck` で節の長さを保って曲げ、首周りの羽は補助ボーン `Ruff` で曲面を保つ。体と綿羽シェルは同じスケルトンの `SkinnedMesh`。羽の根元は取り付け面のボーンとウェイトから動かす
- 色: テクスチャの色の上に、`wingPaint` / `breastPaint` / `throatPaint` / `facePaint` (白い頬・額の白い筋・くちばしの付け根の黒) で塗り分けを重ね、距離のグリッドから出した AO を掛けて頂点色にする
- 下地: メッシュ + 綿羽シェル (`addShells`)。シェルの厚みは膨らみに連動し、目のまわりは出さない (属性 `sm`)
- 羽: `FeatherLayer` (InstancedMesh)。レイヤーは体・頭・尾 (`bodyDefs` / `headDefs` / `tailDefs`)。体と頭の羽はメッシュの表面に面積に比例して植える
  - 羽 1 枚 = 曲げた板ポリゴン + 手続き生成テクスチャ (`featherTexture`)
  - 自由度は 2 つ: 持ち上がり角 `th` とヨー `ph`。それぞれバネ・ダンパ、2 サブステップの半陰的オイラー
  - 目標角 = `rest + puff * pg + ruf` (ruf はなでて乱れた分。時間で減衰)
  - 外力: 根元の加速度から慣性力 + 重力 / 風 (羽の流れに逆らうと浮く) / なでる (`pet()`)
- くちばしと目の細部、止まり木はページで生成する。脚は左右の大腿骨から指先まで骨で動かし、`plant` で片足を止まり木に固定する
- UI: ふくらみ、風の強さ、風向き (鳥から見た向き)、ふくら雀、ぶるぶる、ぴょん、あくび、寝る、なでるモード、首かしげ


## モナちゃんの見た目 (写真から)

- 頭は黒く、ほおは大きな白。ほおの白の上の縁は目の下を通り、下の縁には細い黒い線がある。頭頂の前寄りと目の上に、前後に流れる白い筋が混じる
- くちばしは大きくて、コーラルピンクから赤。アイリングはピンク
- のどから胸は濃いグレーで、体の高さの下4割ほど (腹・下腹・下尾筒) ははっきりした白からクリーム色。境目は脇でわずかに上がる
- 翼は濃いグレーで、その下からクリーム色の風切羽がのぞく。尾は黒い
- 足はピンクで長く、止まり木の上で外へ開く
- 正面から見て頭の幅は体の幅の55〜60%。頭に対してくちばしが大きい

元の写真は `ref/` にある (mona-front.png が一番わかりやすい)。公開リポなので `ref/` はコミットしない

## 改善したいこと (候補)

- 羽の計算を GPU に移す (GPGPU / compute)。羽を増やす、2 段階の LOD
- 羽のパラメータを調整できる UI (lil-gui など): 長さ、硬さ、減衰、膨らみゲイン、風のゲイン
- 見た目: セルフシャドウ / AO、シェルの破綻 (首のつなぎ目)、遠くから見るとアルファテストで羽が欠ける
- 動き: くちばしの開閉、羽づくろい、鳴き声 (WebAudio)、なでた場所に首を向ける
- コードを Vite + TS のモジュールに分割する (bird geometry / feathers / shells / ui)
- モバイルでのパフォーマンス確認

## 確認の仕方

- `python3 -m http.server 8765` を起動してブラウザで開く
- 可動域の試作は `?dev=1&pose=chin` で表示する。`?dev=1` ではコンソールから `rigPose("turnL")` でも切り替えられる。`rigPose("spread", 0.5)` で半開きになる。`turnL`、`turnR`、`breast`、`droop`、`lift`、`spread`、`chin`、`stand`、`fan`、`flick` の10種類で、`rigPose("")` で戻る
- `python3 tools/score/rig.py` で可動域と既存動作を固定時刻で確認する。面の反転、部位別の体積変化、輪郭、胴との干渉、関節角を `tools/score/out/rig.json` に記録し、要確認箇所を `rig.png` に表示する。`wing_contacts` は左右別に、胴と羽の三角形の交差数と、他の羽の根元 1/4 を貫く羽の組を調べる。開きかけも4段階で確認する。
- `?dev=1&skel=1` は羽と綿羽を消して体を線で描き、骨を部位ごとに色分けして重ねる（`pose=` と「かく」も同じ表示で見られる）
- `?dev=1` の「かく」は約5秒の片足での顎かき。 `python3 tools/score/scratch.py` で承認済みの4枚と比較し、`python3 tools/score/rig.py --scratch` で面・輪郭・干渉と、240 Hz での軸足のずれ・爪先と顎の目標点の距離を `out/rig-scratch.json` に記録する。足首・足指の上下関係、顎に近い爪の並びと後趾の張り出しも確認する。`scratch.py` は頭の仰角・顎の下面の向きと、胸の羽板による暗い斑点・毛並みの変化も記録する。`--track CSV` で動画から推定した仰角を併記できる。
- ヘッドレスで確認する場合: `python3 tools/screenshot.py` (Playwright。Mac では GPU、それ以外では SwiftShader で描く)。スクリーンショットを `shots/` に保存して、ページのエラーを表示する
- 見た目を変えたら、静止、膨らみ、風、後ろ向きのスクリーンショットを見て崩れていないか確認すること
- 6方向の基準の図 (`tools/score/target/`、写真から生成した前・左・後ろ・右・上・下の図) との類似度は `python3 tools/score/score.py` で採点する。結果は `tools/score/out/` (score.json と向きごとの比較画像)。続けて `python3 tools/score/vlm_score.py` で Codex にも同じ6方向を採点させ、違いを書き出させる (out/vlm.json)。VLM の点は向きごとに数点揺れるので、2回流して比べる
- 人が見て自然か (気持ち悪くないか) は `python3 tools/score/appeal.py` で Codex に判定させる (out/appeal.json: 0〜100 と gross)。`python3 tools/score/evaluate.py` は 3 つをまとめて流し、0.4×画素 + 0.3×VLM + 0.3×自然さを out/eval.json に書く。gross が true の版は採らない。自然さの点は同じ版でも ±5 ほど揺れるので、2〜3点の差は4回以上流して平均で比べる
- 顔だけの似ぐあいは `python3 tools/score/face.py` で採点する (out/face.json)。写真から Codex に描かせた顔の基準の図 (`tools/score/target/face-*.png`、10度下から見た正面・左・右と、真上・真下) と、同じ向きから撮ったモデルの頭を、くちばしを除いた頭の輪郭で重ねて、頭の形・くちばしの形・模様・色を画素で比べる。採点は首の動きが止まった同じ姿勢で撮るので、同じ版なら毎回同じ点になる。基準の図を描き直したら、首を除く線 `NECK` も引き直す
  - 寝顔は `python3 tools/score/face.py --sleep` で、寝ついた後の顔を正面（10度下）と左から撮り、`sleep-front.png` と `sleep-left.png` を基準に同じ配点で採点する（`out/sleep.json`）。
- 比率は、離れて撮った動画のコマ (横・正面・斜め前) と、同じ向きから画角を狭めて (fov 8 前後、距離 26 前後) 撮ったモデルを、全高 (頭頂から腹の下端) を1として測って比べる。顔のアップの写真はレンズの歪みでくちばしと頭が大きく写るので、寸法の基準にしない。動画での実測は、正面で頭の幅÷体の幅0.55〜0.6、見えている脚の長さ0.22、中指の長さ (爪込み) 0.28

## 方針

- 物理的に正確であることより、「文鳥らしく見える」ことを優先する
- 羽の膨らみは物理ではなく筋肉で羽を立てる動き (目標角で表現)。物理は揺れと外力だけに使う
