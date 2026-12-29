# Work Surface Look

The finish of the work surface `table_top` in every Workbench view, the operator's and the policy's sensor cameras alike (`src/render/studio.ts`).

- Upstream: [ambientCG Wood095](https://ambientcg.com/view?id=Wood095), archive `Wood095_2K-JPG.zip` from `https://ambientcg.com/get?file=Wood095_2K-JPG.zip`
- License: CC0-1.0 (Creative Commons Zero 1.0 Universal, public domain dedication); see <https://creativecommons.org/publicdomain/zero/1.0/>

| File | SHA-256 | Upstream file | Upstream SHA-256 |
| --- | --- | --- | --- |
| `wood095_color.jpg` | `4385885fddc12a3f6389c489efaaebe2b6aa14ff31e49ac727e74f9f39392fa3` | `Wood095_2K-JPG_Color.jpg` | `cfa114637073e16344c317fdbe8bef8977bb227ac4fec12f1b0932dd9f6ddef1` |
| `wood095_roughness.jpg` | `44d6ad83b914521d01b071d51e6e90510d936feb67021011b669cf5a64276436` | `Wood095_2K-JPG_Roughness.jpg` | `9054077f21ab91597182c7beb52ba069e060b4ca4adbd55b092494c048513903` |
| `wood095_normal.jpg` | `c93cbe8ade3e5599ce0b35dc56aa3b23255e3088ebf0281944066f33ba1f97c6` | `Wood095_2K-JPG_NormalGL.jpg` | `59832e482ce58d28028e2a966c8d6d29b6724b2618438dd269a030db45b049cf` |

The archive's SHA-256 is `89baf84c1c02dc5ca435896559ac2f53e6d6a2991f602aea43cafe83868dd1fc`.

## Changes

Each upstream `2048 × 1024` JPEG is resampled to `1024 × 512` and written at the highest JPEG quality without a color profile (macOS `sips -Z 1024 -d profile -s format jpeg -s formatOptions best`). The color map is sRGB. The roughness and normal maps hold numbers, and the normal map keeps the OpenGL convention (`+Y` up).
