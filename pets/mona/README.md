# モナちゃん 🐦

![まばたきしてジャンプするモナちゃん](hop.gif)

ChatGPT Pets 用の桜文鳥「モナちゃん」のバックアップです。正面から見て右の額に大きな白い斑、左に短い白い筋が3本あります。

## 別のPCで復元する

1. Pets の一覧にモナちゃんがあれば、そのまま選びます。
2. 見つからない場合は [spritesheet.png](spritesheet.png) を開き、GitHub の「Download raw file」で原寸の PNG を保存します。
3. Pets が使えるチャットに画像を添付し、次のように依頼します。

> この完成済みの v2 スプライトシートを描き直さずに検証して、名前「モナちゃん」、説明「左右で違う白い額の模様と、珊瑚色のくちばしが目印の桜文鳥。ふっくら羽を膨らませて、ぴょんと跳ねます。」で登録し、選択して。

アップロード画面が 1536 × 1872 ピクセルを指定する場合は、[spritesheet-v1.png](spritesheet-v1.png) を使います。[Pets の公式ガイド](https://learn.chatgpt.com/docs/pets?surface=app)も参照してください。

| ファイル | サイズ | 内容 |
| --- | --- | --- |
| spritesheet.png | 1536 × 2288 | 登録に使った v2 原本。9種類の動きと16方向の視線、計73コマ |
| spritesheet-v1.png | 1536 × 1872 | v2 の先頭9行を原寸で保存した互換版。視線を除く57コマ |
| hop.gif | 192 × 208 | ジャンプのプレビュー |

両方の PNG は Pets で検証済みです。3D モデルとは独立して使えます。

## SHA-256

```text
a904bb8fe618d746bba9d2f624cb89d2fdfdc2e11e6ad02b1dd21ab1a1f6db7f  spritesheet.png
e4865a526d2c668a88be662a5cbf1810d6287d04f34e16dd54aa1fb11636fb33  spritesheet-v1.png
```
