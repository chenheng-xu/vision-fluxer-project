# Vision Fluxer: project page

Project page of **Learning Dynamic Global Kernels for Visual Recognition and Generation**
(Chenheng Xu, Dan Wu, Ying Nian Wu, Yixin Zhu).

| File | Content |
|---|---|
| `index.html`, `style.css` | the page; no build step |
| `demo.js` | the demo: ViF-T in the browser with ONNX Runtime Web, loaded from jsDelivr at the first run |
| `demo/vif_tiny.onnx` | ViF-T with its weights in 8 bits; image `[1, 3, 224, 224]` in 0..1 to class probabilities and the kernels of three stages |
| `demo/samples/` | example images in the public domain |
| `assets/` | figures of the paper |

Preview: `python3 -m http.server` in this folder, then open <http://localhost:8000>.

**Links.** The arXiv button is marked "soon". When the paper is there, replace the `<span class="btn soon">` in
`index.html` by `<a class="btn" href="...">` and drop the small note.
