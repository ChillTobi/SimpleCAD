# SimpleCAD
SimpleCAD is an open source construction tool, which it's main idea is to make it's useability as easy as possible. 
Objects are created always with a sketch which can be extruded to different forms and every extrusion itself can hold again a sketch, this makes it clear how the object relationships are.
It also contains an Assembly and Technical Drawing Tool.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="doc/scad_construction.png">
  <img alt="Logo" src="doc/scad_construction.png">
</picture>

### Construction Tools
- Sketcher (create 2D drawings for extrusion, supported by different reference and constraint options or import SVG or DXF files; group geometry into rigid bodies and create multiple copies as matrix or circular arrangement)
- Extrusion (Standard add or remove material perpendicular in sketch direction or extrude on a surface directly)
- Ring Extrusion (Circular add or remove material with a given radius around the Sketch or World plane, with helical mode)
- Surface (add surface plane for a sketch)
- Cut mode (place a plane at which an extrusion will be cut for visibility)
- Draft (creates angled shapes)
- Merge (create bridges between objects e.g. flat surface to rounded surface)
- Chamfers
- Fillets
- Gear generator (Spur, Ring, Planetry, Bevel, Rack, Helical) with an additional counter part
- Thread generator (Customize or Standard metric coarse/fine, Unified, G and NPT pipe, trapezoidal and self-tapping threads; tolerance classes, left-hand)
- Bearing library (deep-groove, angular-contact, needle and plain bearings inserted as parts, with ISO 492 ring tolerances and recommended shaft / housing seats)
- Measurement

### Additional Tools
- Technical Drawing (creates standarized drawings and export them to PDF, SVG or DXF; tolerances and ISO 286 fits, geometric tolerances, surface and weld symbols, chamfer / arc / baseline / chain / ordinate dimensions, hole and thread callouts read from the model, notes, balloons, parts list, hole table, mm / inch and dual units; full, half, offset, aligned, removed and revolved sections, detail and auxiliary views, broken views, broken-out sections, hatching by material; simplified gears with gear data table, thread callouts from the thread definition; bearing seat fits with shoulder and fillet note, tolerance stack-up table (worst case and statistical); assembly drawings with parts list, balloons numbered from the clicked part and exploded views with trace lines)
- Assembly (import SimpleCAD objects but also STEP and STL files to create a complete construction; fit check of shaft / bore pairs and clearance check with the failing pair highlighted)
- CAM add-on (2.5D milling of a part on a CNC router: Face, Profile with holding tabs, Pocket with islands, Drill, Chamfer / deburr and Engrave / V-carve of text, cutting and engraving with a diode laser, with tool library, toolpath preview, playback of the job with the stock being cut and compared with the part, checks, G-code for GRBL and a setup sheet as PDF; also shows, plays and checks G-code files of other programs, those in inches converted to mm; metric only otherwise)

### Export
- STEP or STL files
- G-code (.nc) for GRBL 1.1 machines (CAM add-on). Always make a dry run above the stock before you mill.


## Sketch
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="doc/scad_sketcher.png">
  <img alt="Logo" src="doc/scad_sketcher.png">
</picture>

