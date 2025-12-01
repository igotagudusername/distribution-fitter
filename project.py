import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

#sets text to wide and the title of the page to distribution, chose wide because ai recomended it to fit data better.
st.set_page_config(page_title="Distribution Fitter", layout="wide")

#name of overall page
st.title("Andrew's Statistical Distribution Fitting Tool")

#dict with all my distribution options, chose them at random basically with only some handpicked ones
distributions = {
    'Normal': stats.norm,
    'Gamma': stats.gamma,
    'Exponential': stats.expon,
    'Weibull': stats.weibull_min,
    'Log-Normal': stats.lognorm,
    'Beta': stats.beta,
    'Chi-Square': stats.chi2,
    'Uniform': stats.uniform,
    'Rayleigh': stats.rayleigh,
    'Pareto': stats.pareto,
    'Cauchy': stats.cauchy,
    'Laplace': stats.laplace
}

#split the layout into two columns, one for data input and one for output of the graph, [1,2] makes the right double in width of the left
col1, col2 = st.columns([1, 2])

#starting with the data input column
with col1:
    st.subheader("Data Input")

    #radio lets you choose only one option at a time
    input_options = ["Manual Entry", "File Upload"]
    input_method = st.radio("Choose input method:", input_options)
    
    #manual entry option
    if input_method == "Manual Entry":
        data_text = st.text_area("Enter data (seperate each datapoint with a comma or space):")
        if data_text:
            try:
                data = np.array([float(x.strip()) for x in data_text.replace(',', ' ').split()])
            except:
                st.error("Invalid data format")
                data = None
                
    #csv upload option
    else:
        uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
        #takes an uploaded CSV file and takes the data from it
        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            #reads the data
            data = df.iloc[:, 0].values
        else:
            data = None
    
    #tells user that their data was uploaded succesfully
    if data is not None and len(data) > 0:
        st.success(f"Succesfully loaded {len(data)} data points")
        
        #extra info required
        with st.expander("Data Statistics"):
            st.write(f"Mean: {np.mean(data):.3f}")
            st.write(f"Standard Deviation: {np.std(data):.3f}")
            st.write(f"Minimum: {np.min(data):.3f}")
            st.write(f"Maximum: {np.max(data):.3f}")

#displaying data inputted
with col2:
    if data is not None and len(data) > 0:
        st.subheader("Distribution Fitting")
        
        #options between auto and manual fit
        tab1, tab2 = st.tabs(["Auto Fit", "Manual Fit"])
        
        with tab1:
            #select one of the distribution options listed at beginning
            dist_name = st.selectbox("Select distribution:", list(distributions.keys()))
            dist = distributions[dist_name]
            
            if st.button("Fit Distribution"):
                try:
                    params = dist.fit(data)
                    fitted_dist = dist(*params)
                    fig, ax = plt.subplots(figsize=(8, 6))
                    ax.hist(data, bins=30, density=True, alpha=0.6, color='blue', label='Data')
                    x = np.linspace(np.min(data), np.max(data), 200)
                    ax.plot(x, fitted_dist.pdf(x), 'r-', linewidth=2, label='Fitted Distribution')
                    ax.set_xlabel('Value')
                    ax.set_ylabel('Density')
                    ax.set_title(f'{dist_name} Distribution Fit')
                    ax.legend()
                    ax.grid(True, alpha=0.3)
                    
                    st.pyplot(fig)
                    
                    st.subheader("Fitted Parameters")
                    for i, param in enumerate(params):
                        st.write(f"Parameter {i+1}: {param:.4f}")
                    
                    predicted = fitted_dist.pdf(np.sort(data))
                    hist_vals, bin_edges = np.histogram(data, bins=30, density=True)
                    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
                    predicted_at_bins = fitted_dist.pdf(bin_centers)
                    
                    mse = np.mean((hist_vals - predicted_at_bins)**2)
                    mae = np.mean(np.abs(hist_vals - predicted_at_bins))
                    
                    st.subheader("Fit Quality")
                    st.write(f"Mean Squared Error: {mse:.3f}")
                    st.write(f"Mean Absolute Error: {mae:.3f}")
                    
                except Exception as e:
                    st.error(f"Fitting failed: {str(e)}")
        
        #ill be honest still cannot understand how this works cause i dont understand how half the distributions work...
        with tab2:
            st.write("Adjust parameters manually:")
            dist_name_manual = st.selectbox("Select distribution:", list(distributions.keys()), key='manual')
            dist_manual = distributions[dist_name_manual]
            
            if dist_name_manual == 'Normal':
                mean_data = float(np.mean(data))
                min_data = float(np.min(data))
                max_data = float(np.max(data))
                loc = st.slider("Mean (loc)", min_data, max_data, mean_data)
                std_data = float(np.std(data))
                scale = st.slider("Std Dev (scale)", 0.1, std_data * 3, std_data)
                manual_params = (loc, scale)
            elif dist_name_manual == 'Gamma':
                a = st.slider("Shape (a)", 0.1, 10.0, 2.0)
                min_data = float(np.min(data))
                max_data = float(np.max(data))
                loc = st.slider("Location (loc)", min_data, max_data, 0.0)
                scale = st.slider("Scale", 0.1, 5.0, 1.0)
                manual_params = (a, loc, scale)
            elif dist_name_manual == 'Exponential':
                min_data = float(np.min(data))
                max_data = float(np.max(data))
                loc = st.slider("Location (loc)", min_data, max_data, 0.0)
                scale = st.slider("Scale", 0.1, 10.0, 1.0)
                manual_params = (loc, scale)
            elif dist_name_manual == 'Weibull':
                c = st.slider("Shape (c)", 0.1, 5.0, 1.5)
                min_data = float(np.min(data))
                max_data = float(np.max(data))
                loc = st.slider("Location (loc)", min_data, max_data, 0.0)
                scale = st.slider("Scale", 0.1, 10.0, 1.0)
                manual_params = (c, loc, scale)
            elif dist_name_manual == 'Log-Normal':
                s = st.slider("Shape (s)", 0.1, 3.0, 0.5)
                min_data = float(np.min(data))
                max_data = float(np.max(data))
                loc = st.slider("Location (loc)", min_data, max_data, 0.0)
                scale = st.slider("Scale", 0.1, 5.0, 1.0)
                manual_params = (s, loc, scale)
            elif dist_name_manual == 'Beta':
                a = st.slider("Alpha (a)", 0.1, 10.0, 2.0)
                b = st.slider("Beta (b)", 0.1, 10.0, 2.0)
                min_data = float(np.min(data))
                max_data = float(np.max(data))
                loc = st.slider("Location (loc)", min_data, max_data, 0.0)
                scale = st.slider("Scale", 0.1, 5.0, 1.0)
                manual_params = (a, b, loc, scale)
            elif dist_name_manual == 'Uniform':
                min_data = float(np.min(data))
                max_data = float(np.max(data))
                loc = st.slider("Start (loc)", min_data, max_data, min_data)
                scale = st.slider("Width (scale)", 0.1, max_data - min_data, (max_data - min_data) / 2)
                manual_params = (loc, scale)
            elif dist_name_manual == 'Chi-Square':
                df = st.slider("Degrees of freedom (df)", 1, 30, 5)
                min_data = float(np.min(data))
                max_data = float(np.max(data))
                loc = st.slider("Location (loc)", min_data, max_data, 0.0)
                scale = st.slider("Scale", 0.1, 5.0, 1.0)
                manual_params = (df, loc, scale)
            elif dist_name_manual == 'Rayleigh':
                min_data = float(np.min(data))
                max_data = float(np.max(data))
                loc = st.slider("Location (loc)", min_data, max_data, 0.0)
                scale = st.slider("Scale", 0.1, 10.0, 1.0)
                manual_params = (loc, scale)
            elif dist_name_manual == 'Pareto':
                b = st.slider("Shape (b)", 0.1, 10.0, 2.0)
                min_data = float(np.min(data))
                max_data = float(np.max(data))
                loc = st.slider("Location (loc)", min_data, max_data, 0.0)
                scale = st.slider("Scale", 0.1, 5.0, 1.0)
                manual_params = (b, loc, scale)
            elif dist_name_manual == 'Cauchy':
                min_data = float(np.min(data))
                max_data = float(np.max(data))
                loc = st.slider("Location (loc)", min_data, max_data, float(np.median(data)))
                scale = st.slider("Scale", 0.1, 10.0, 1.0)
                manual_params = (loc, scale)
            elif dist_name_manual == 'Laplace':
                min_data = float(np.min(data))
                max_data = float(np.max(data))
                loc = st.slider("Location (loc)", min_data, max_data, float(np.mean(data)))
                scale = st.slider("Scale", 0.1, 10.0, 1.0)
                manual_params = (loc, scale)
                
            if manual_params:
                try:
                    manual_dist = dist_manual(*manual_params)
                    fig, ax = plt.subplots(figsize=(8, 6))
                    ax.hist(data, bins=30, density=True, alpha=0.6, color='blue', label='Data')
                    x = np.linspace(np.min(data), np.max(data), 200)
                    ax.plot(x, manual_dist.pdf(x), 'g-', linewidth=2, label='Manual Distribution')
                    ax.set_xlabel('Value')
                    ax.set_ylabel('Density')
                    ax.set_title(f'{dist_name_manual} Distribution (Manual)')
                    ax.legend()
                    ax.grid(True, alpha=0.3)    
                    st.pyplot(fig)
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    else:
        st.info("Please enter data")