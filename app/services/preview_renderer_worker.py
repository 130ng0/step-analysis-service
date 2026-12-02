from __future__ import annotations

import os
import sys
import math

from app.slice_rotations import SLICE_ROTATIONS


def render_stl_to_png(stl_path: str, output_path: str, orientation: str = "model") -> None:
    import vtk
    from PIL import Image, PngImagePlugin

    reader = vtk.vtkSTLReader()
    reader.SetFileName(stl_path)
    reader.Update()
    polydata = reader.GetOutput()
    if polydata is None or polydata.GetNumberOfCells() == 0:
        raise RuntimeError("STL contains no renderable cells")

    clean = vtk.vtkCleanPolyData()
    if orientation in SLICE_ROTATIONS and orientation != "original":
        matrix = vtk.vtkMatrix4x4()
        matrix.Identity()
        for row, axis in enumerate(SLICE_ROTATIONS[orientation]):
            matrix.SetElement(row, row, 0)
            matrix.SetElement(row, abs(axis) - 1, 1 if axis > 0 else -1)
        transform = vtk.vtkTransform()
        transform.SetMatrix(matrix)
        rotated = vtk.vtkTransformPolyDataFilter()
        rotated.SetTransform(transform)
        rotated.SetInputData(polydata)
        clean.SetInputConnection(rotated.GetOutputPort())
    else:
        clean.SetInputData(polydata)
    clean.PointMergingOn()
    clean.Update()

    normals = vtk.vtkPolyDataNormals()
    normals.SetInputConnection(clean.GetOutputPort())
    normals.ConsistencyOn()
    normals.AutoOrientNormalsOn()
    normals.SplittingOn()
    normals.SetFeatureAngle(38.0)
    normals.Update()

    surface_mapper = vtk.vtkPolyDataMapper()
    surface_mapper.SetInputConnection(normals.GetOutputPort())
    surface_mapper.ScalarVisibilityOff()

    surface = vtk.vtkActor()
    surface.SetMapper(surface_mapper)
    prop = surface.GetProperty()
    prop.SetColor(0.58, 0.60, 0.63)
    prop.SetOpacity(1.0)
    prop.SetInterpolationToPhong()
    prop.SetAmbient(0.46)
    prop.SetDiffuse(0.68)
    prop.SetSpecular(0.12)
    prop.SetSpecularPower(18.0)

    renderer = vtk.vtkRenderer()
    renderer.SetBackground(1.0, 1.0, 1.0)
    renderer.AddActor(surface)

    render_window = vtk.vtkRenderWindow()
    render_window.SetOffScreenRendering(1)
    render_window.SetSize(700, 560)
    render_window.SetMultiSamples(8)
    render_window.AddRenderer(renderer)

    camera = renderer.GetActiveCamera()
    if orientation in SLICE_ROTATIONS:
        xmin, xmax, ymin, ymax, zmin, zmax = clean.GetOutput().GetBounds()
        padding = max(xmax - xmin, ymax - ymin, zmax - zmin) * 0.10
        # Match the former build-plane framing while rendering only the part.
        framing_bounds = (
            xmin - padding, xmax + padding,
            ymin - padding, ymax + padding,
            zmin - padding * 0.02, zmax,
        )
        camera.SetPosition(1, -2, 1.4)
        camera.SetFocalPoint(0, 0, 0)
        camera.SetViewUp(0, 0, 1)
        renderer.ResetCamera(framing_bounds)
    else:
        renderer.ResetCamera()
        camera.Azimuth(-52.0)
        camera.Elevation(-24.0)
    camera.OrthogonalizeViewUp()
    camera.ParallelProjectionOn()
    camera.SetParallelScale(camera.GetParallelScale() * 1.08)
    renderer.ResetCameraClippingRange()

    feature_edges = vtk.vtkFeatureEdges()
    feature_edges.SetInputConnection(clean.GetOutputPort())
    feature_edges.BoundaryEdgesOn()
    feature_edges.FeatureEdgesOn()
    feature_edges.SetFeatureAngle(18.0)
    feature_edges.ManifoldEdgesOff()
    feature_edges.NonManifoldEdgesOn()

    bounds = clean.GetOutput().GetBounds()
    dx = bounds[1] - bounds[0]
    dy = bounds[3] - bounds[2]
    dz = bounds[5] - bounds[4]
    diag = max((dx * dx + dy * dy + dz * dz) ** 0.5, 1e-6)

    feature_tubes = vtk.vtkTubeFilter()
    feature_tubes.SetInputConnection(feature_edges.GetOutputPort())
    feature_tubes.SetRadius(diag * 0.00105)
    feature_tubes.SetNumberOfSides(6)
    feature_tubes.CappingOn()

    feature_mapper = vtk.vtkPolyDataMapper()
    feature_mapper.SetInputConnection(feature_tubes.GetOutputPort())
    feature_mapper.ScalarVisibilityOff()
    feature_actor = vtk.vtkActor()
    feature_actor.SetMapper(feature_mapper)
    feature_actor.GetProperty().SetColor(0.018, 0.020, 0.024)
    feature_actor.GetProperty().SetAmbient(1.0)
    feature_actor.GetProperty().SetDiffuse(0.0)
    renderer.AddActor(feature_actor)

    silhouette = vtk.vtkPolyDataSilhouette()
    silhouette.SetInputConnection(clean.GetOutputPort())
    silhouette.SetCamera(camera)
    silhouette.SetEnableFeatureAngle(0)
    silhouette.SetBorderEdges(1)
    silhouette.SetPieceInvariant(1)

    silhouette_tubes = vtk.vtkTubeFilter()
    silhouette_tubes.SetInputConnection(silhouette.GetOutputPort())
    silhouette_tubes.SetRadius(diag * 0.00135)
    silhouette_tubes.SetNumberOfSides(6)
    silhouette_tubes.CappingOn()

    silhouette_mapper = vtk.vtkPolyDataMapper()
    silhouette_mapper.SetInputConnection(silhouette_tubes.GetOutputPort())
    silhouette_mapper.ScalarVisibilityOff()
    silhouette_actor = vtk.vtkActor()
    silhouette_actor.SetMapper(silhouette_mapper)
    silhouette_actor.GetProperty().SetColor(0.0, 0.0, 0.0)
    silhouette_actor.GetProperty().SetAmbient(1.0)
    silhouette_actor.GetProperty().SetDiffuse(0.0)
    renderer.AddActor(silhouette_actor)

    renderer.RemoveAllLights()
    key = vtk.vtkLight()
    key.SetLightTypeToSceneLight()
    key.SetPosition(-1.0, -1.2, 2.0)
    key.SetFocalPoint(0.0, 0.0, 0.0)
    key.SetIntensity(0.88)
    renderer.AddLight(key)

    fill = vtk.vtkLight()
    fill.SetLightTypeToSceneLight()
    fill.SetPosition(1.2, 0.8, 1.0)
    fill.SetFocalPoint(0.0, 0.0, 0.0)
    fill.SetIntensity(0.52)
    renderer.AddLight(fill)

    try:
        render_window.Render()
        frame = None
        if orientation in SLICE_ROTATIONS:
            # Preserve the old crop and portrait rotation after the plate is hidden.
            projected = []
            for x in (framing_bounds[0], framing_bounds[1]):
                for y in (framing_bounds[2], framing_bounds[3]):
                    renderer.SetWorldPoint(x, y, framing_bounds[4], 1)
                    renderer.WorldToDisplay()
                    px, py, _ = renderer.GetDisplayPoint()
                    projected.append((px, 560 - py))
            frame = (
                math.floor(min(p[0] for p in projected)), math.floor(min(p[1] for p in projected)),
                math.ceil(max(p[0] for p in projected)), math.ceil(max(p[1] for p in projected)),
            )

        capture = vtk.vtkWindowToImageFilter()
        capture.SetInput(render_window)
        capture.SetInputBufferTypeToRGB()
        capture.ReadFrontBufferOff()
        capture.Update()

        writer = vtk.vtkPNGWriter()
        writer.SetFileName(output_path)
        writer.SetInputConnection(capture.GetOutputPort())
        writer.Write()
        if frame:
            with Image.open(output_path) as image:
                metadata = PngImagePlugin.PngInfo()
                metadata.add_text("nevo_preview_frame", ",".join(str(value) for value in frame))
                image.save(output_path, pnginfo=metadata)
    finally:
        try:
            render_window.Finalize()
        except Exception:
            pass

    if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
        raise RuntimeError("VTK produced no PNG output")


def main() -> int:
    if len(sys.argv) not in (3, 4):
        print("usage: python -m app.services.preview_renderer_worker INPUT.stl OUTPUT.png [ORIENTATION]", file=sys.stderr)
        return 2
    try:
        render_stl_to_png(*sys.argv[1:])
        return 0
    except Exception as exc:
        print(f"preview renderer failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
