# Studio Optimizer

## 💡 About
Studio Optimizer is a Blender addon that gets your models ready for [Studio Eleven](https://github.com/Tiniifan/studio_eleven):

- **Reduces the number of faces** of your models, so they run better
- **Splits the models that use more than 24 bones**, since past this limit the model can explode in some games (Yo-Kai Watch 1, 2, 3, Blasters, Snack World)

Your animations keep working after the optimization.

## ⚠️ Compatibility
- **Minimum Blender version:** 2.8
- **Maximum Blender version:** 3.4
- **Important:** The addon may not function properly on Blender versions beyond 3.4

## 🛠️ Installation

1. Zip the `studio_optimizer` folder (or download the `.zip` of the addon)
2. Open Blender and navigate to **Edit** → **Preferences** → **Add-ons**
3. Click **Install** and select the `.zip` file
4. Enable the addon by checking the checkbox next to "Studio Optimizer"

## 🚀 Usage

1. In Object Mode, select the models to optimize
2. In the 3D View, open **Object** → **Optimize the model for studio_eleven**
3. Choose the options, then click **OK**:
   - **Reduce Faces**: simplifies the models
     - **Automatic** (on by default): removes as many faces as possible while the shape and the texturing stay
       within 0.45 % of the size of each mesh. Nothing to tune: each mesh gets its own setting
     - **Max Error** (when Automatic is off): raise it to remove more faces
   - **Split Meshes Over 24 Bones**: cuts the models that use too many bones into several parts (`Body`, `Body_1`, `Body_2`...)

A message at the bottom of Blender tells how many faces were removed and how many models were split.

## 🎯 How the automatic mode works
The simplifier removes faces until a limit, **Max Error**. The automatic mode looks for the highest limit each mesh
can take: it tries a limit, then measures how far the original surface is from the simplified one, the texturing
included (the UVs sliding on the surface count, not only the shape), and keeps the highest limit whose result stays
within the tolerance.

The tolerance (0.45 % of the mesh size, for 95 % of the surface) comes from the models of Inazuma Eleven Victory
Road compared with the 3DS versions Level-5 made of them (128 meshes of 20 special techniques of Inazuma Eleven GO):
about half of the effect meshes are the 3DS mesh subdivided, which the simplifier finds back exactly, and the
remodelled ones are about 1 % away from the Victory Road shape. 0.45 % stays under every remodelling Level-5 accepted.

Animals, dragons and other characters need it most: on them the texture starts sliding long before the silhouette
changes, so a fixed Max Error that suits a flat effect blurs their texture.

## 📄 License

This project is open-source and available under the terms specified in the repository license.
