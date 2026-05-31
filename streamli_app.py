import tempfile
from pathlib import Path

import streamlit as st

# Use non-GUI backend for Streamlit/server environment
import matplotlib
matplotlib.use("Agg")

# Import your existing functions from h5_to_heatmap.py
from h5_to_heatmap import read_prpd_h5, plot_prpd_heatmap


st.set_page_config(
    page_title="H5 to PRPD Heatmap",
    page_icon="📊",
    layout="centered"
)

st.title("H5 to PRPD Heatmap Converter")

st.write(
    "Upload a PRPD `.h5` file and the app will generate the heatmap image using "
    "the existing functions from `h5_to_heatmap.py`."
)

uploaded_file = st.file_uploader(
    "Choose an H5 file",
    type=["h5", "hdf5"]
)

with st.sidebar:
    st.header("Plot settings")

    plot_title = st.text_input(
        "Heatmap title",
        value="PRPD Heatmap"
    )

    output_filename = st.text_input(
        "Output image name",
        value="prpd_heatmap.png"
    )

    axis_source = st.selectbox(
        "Axis metadata source",
        options=["data", "settings"],
        index=0
    )

    color_mode = st.selectbox(
        "Color scale",
        options=["Log color scale", "Linear color scale"],
        index=0
    )

    use_log_color = color_mode == "Log color scale"


if uploaded_file is not None:
    st.success(f"Uploaded file: {uploaded_file.name}")

    if st.button("Generate heatmap"):
        try:
            with st.spinner("Generating heatmap..."):

                with tempfile.TemporaryDirectory() as tmpdir:
                    tmpdir = Path(tmpdir)

                    input_path = tmpdir / uploaded_file.name
                    output_path = tmpdir / output_filename

                    # Save uploaded Streamlit file to a temporary H5 file
                    with open(input_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                    # Use your existing function
                    data, x_edges, y_edges, info = read_prpd_h5(
                        h5_path=str(input_path),
                        axis_source=axis_source
                    )

                    # Use your existing plotting function
                    plot_prpd_heatmap(
                        data=data,
                        x_edges=x_edges,
                        y_edges=y_edges,
                        output_path=str(output_path),
                        title=plot_title,
                        use_log_color=use_log_color
                    )

                    # Read generated image as bytes before temp folder is deleted
                    image_bytes = output_path.read_bytes()

                st.subheader("Generated Heatmap")
                st.image(image_bytes, caption=plot_title, use_container_width=True)

                st.download_button(
                    label="Download heatmap image",
                    data=image_bytes,
                    file_name=output_filename,
                    mime="image/png"
                )

                st.subheader("File information")

                col1, col2 = st.columns(2)

                with col1:
                    st.write("**Data shape:**", info["data_shape"])
                    st.write("**Data type:**", str(info["data_type"]))
                    st.write("**Max count:**", info["max_count"])
                    st.write("**Total count:**", info["total_count"])
                    st.write("**Non-zero bins:**", info["non_zero_bins"])

                with col2:
                    st.write("**X min:**", info["x_min"])
                    st.write("**X max:**", info["x_max"])
                    st.write("**X type:**", info["x_type"])
                    st.write("**Y min:**", info["y_min"])
                    st.write("**Y max:**", info["y_max"])
                    st.write("**Y type:**", info["y_type"])

        except Exception as e:
            st.error("Something went wrong while generating the heatmap.")
            st.exception(e)

else:
    st.info("Upload an `.h5` file to begin.")