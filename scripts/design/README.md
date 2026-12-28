# Evidence folio artwork

The LightStack landing page and repository README use the same original procedural Blender model. A question slip, four different retrieval specimens, a stitched open folio and fictional source markers illustrate how retrieval evidence can support a cited answer. The artwork does not depict real documents, a query run, an assigned source-to-mode mapping or a successful verification.

Render locally with Blender 4.3 (Cycles CPU) and Pillow:

```sh
blender -b -t 2 -P scripts/design/render-evidence-folio.py -- /tmp/lightstack-folio.png
python3 -c 'from PIL import Image; Image.open("/tmp/lightstack-folio.png").convert("RGBA").save("website/assets/evidence-folio.webp", quality=88, method=6)'
```

The original scene uses modeled hardback covers, paper leaves, stitches, enamel evidence tabs with geometric search glyphs and citation tags. The transparent WebP is shared by the README and the actual documentation home, with an optional finite entrance animation. No runtime 3D, third-party textures, models, imagery, or generated metrics are needed. The website's existing theme preference, navigation, docs, and local demo are unchanged.
