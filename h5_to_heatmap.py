import argparse
import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm


def make_axis_edges(axis_min, axis_max, resolution, axis_type):
    """
    Create bin edges for linear or logarithmic axis.

    For your file:
    X axis = linear, 0 to 360 degrees, 360 bins
    Y axis = log, 1e-5 to 100 V/m, 512 bins
    """

    if axis_type == "log":
        return np.logspace(
            np.log10(axis_min),
            np.log10(axis_max),
            resolution + 1
        )

    return np.linspace(axis_min, axis_max, resolution + 1)


def read_prpd_h5(h5_path, axis_source="data"):
    """
    Read PRPD heatmap matrix and metadata from H5 file.

    Your H5 file contains:
    /data dataset with shape (512, 360)

    Rows    = Y axis bins
    Columns = X axis bins
    """

    with h5py.File(h5_path, "r") as f:
        if "data" not in f:
            raise KeyError("Dataset '/data' was not found in this H5 file.")

        data = f["data"][:]
        data_attrs = dict(f["data"].attrs)

        if axis_source == "settings" and "settings" in f:
            axis_attrs = dict(f["settings"].attrs)
        else:
            axis_attrs = data_attrs

        root_attrs = dict(f.attrs)

    x_min = float(axis_attrs["x.min"])
    x_max = float(axis_attrs["x.max"])
    x_type = str(axis_attrs["x.type"])

    y_min = float(axis_attrs["y.min"])
    y_max = float(axis_attrs["y.max"])
    y_type = str(axis_attrs["y.type"])

    y_resolution, x_resolution = data.shape

    x_edges = make_axis_edges(
        axis_min=x_min,
        axis_max=x_max,
        resolution=x_resolution,
        axis_type=x_type
    )

    y_edges = make_axis_edges(
        axis_min=y_min,
        axis_max=y_max,
        resolution=y_resolution,
        axis_type=y_type
    )

    info = {
        "data_shape": data.shape,
        "data_type": data.dtype,
        "x_min": x_min,
        "x_max": x_max,
        "x_type": x_type,
        "x_resolution": x_resolution,
        "y_min": y_min,
        "y_max": y_max,
        "y_type": y_type,
        "y_resolution": y_resolution,
        "max_count": int(np.max(data)),
        "total_count": int(np.sum(data)),
        "non_zero_bins": int(np.count_nonzero(data)),
        "root_attrs": root_attrs,
    }

    return data, x_edges, y_edges, info


def plot_prpd_heatmap(
    data,
    x_edges,
    y_edges,
    output_path,
    title="PRPD Heatmap",
    use_log_color=True
):
    """
    Plot PRPD heatmap.

    X axis = phase angle in degrees
    Y axis = amplitude in V/m, log scale
    Z value = count/intensity

    Important:
    The H5 data is stored like an image, where row 0 is the top.
    Matplotlib expects row 0 at the bottom for pcolormesh.
    Therefore we flip the data vertically.
    """

    # Fix inverted vertical direction
    data = np.flipud(data)

    plt.figure(figsize=(12, 7))

    if use_log_color:
        masked_data = np.ma.masked_where(data <= 0, data)

        mesh = plt.pcolormesh(
            x_edges,
            y_edges,
            masked_data,
            shading="auto",
            norm=LogNorm(vmin=1, vmax=max(1, data.max()))
        )
    else:
        mesh = plt.pcolormesh(
            x_edges,
            y_edges,
            data,
            shading="auto"
        )

    plt.colorbar(mesh, label="Count")

    plt.xlabel("Phase angle [degree]")
    plt.ylabel("Amplitude [V/m]")
    plt.title(title)

    plt.xlim(x_edges[0], x_edges[-1])
    plt.ylim(y_edges[0], y_edges[-1])

    plt.yscale("log")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.show()

    print(f"Saved heatmap to: {output_path}")

def print_file_info(info):
    """
    Print useful information about the PRPD H5 file.
    """

    print("\n========== PRPD H5 File Info ==========")
    print(f"Data shape: {info['data_shape']}")
    print(f"Data type: {info['data_type']}")

    print("\nX axis:")
    print(f"  Min: {info['x_min']}")
    print(f"  Max: {info['x_max']}")
    print(f"  Type: {info['x_type']}")
    print(f"  Resolution: {info['x_resolution']} bins")

    print("\nY axis:")
    print(f"  Min: {info['y_min']}")
    print(f"  Max: {info['y_max']}")
    print(f"  Type: {info['y_type']}")
    print(f"  Resolution: {info['y_resolution']} bins")

    print("\nZ / heatmap values:")
    print(f"  Max count: {info['max_count']}")
    print(f"  Total count: {info['total_count']}")
    print(f"  Non-zero bins: {info['non_zero_bins']}")

    print("\nRoot attributes:")
    for key, value in info["root_attrs"].items():
        print(f"  {key}: {value}")

    print("=======================================\n")


def main():
    parser = argparse.ArgumentParser(
        description="Plot PRPD heatmap from Omicron-style H5 file."
    )

    parser.add_argument(
        "h5_file",
        help="Path to the PRPD .h5 file"
    )

    parser.add_argument(
        "--output",
        default="prpd_heatmap.png",
        help="Output image filename"
    )

    parser.add_argument(
        "--title",
        default="PRPD Heatmap",
        help="Plot title"
    )

    parser.add_argument(
        "--axis-source",
        choices=["data", "settings"],
        default="data",
        help="Use axis metadata from /data or /settings"
    )

    parser.add_argument(
        "--linear-color",
        action="store_true",
        help="Use linear color scale instead of logarithmic color scale"
    )

    args = parser.parse_args()

    data, x_edges, y_edges, info = read_prpd_h5(
        args.h5_file,
        axis_source=args.axis_source
    )

    print_file_info(info)

    plot_prpd_heatmap(
        data=data,
        x_edges=x_edges,
        y_edges=y_edges,
        output_path=args.output,
        title=args.title,
        use_log_color=not args.linear_color
    )


if __name__ == "__main__":
    main()