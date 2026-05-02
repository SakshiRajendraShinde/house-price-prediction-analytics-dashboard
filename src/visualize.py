import matplotlib.pyplot as plt
import seaborn as sns

# Global dark theme
def set_dark_theme():
    plt.style.use("dark_background")
    sns.set_palette("viridis")


# 1️⃣ Correlation Heatmap (Color-based feature relation)
def heatmap(df):
    set_dark_theme()
    
    plt.figure(figsize=(10, 6))
    sns.heatmap(
        df.corr(),
        annot=True,
        cmap="coolwarm",   # intelligent color mapping
        fmt=".2f",
        linewidths=0.5
    )
    
    plt.title("Correlation Between Features", fontsize=14)
    plt.savefig("images/heatmap.png", transparent=True)
    plt.close()


# 2️⃣ Price Distribution (Histogram + KDE)
def price_distribution(df):
    set_dark_theme()
    
    plt.figure(figsize=(10, 6))
    sns.histplot(
        df["price"],
        bins=30,
        kde=True,
        color="#00FFFF"   # neon cyan
    )
    
    plt.title("Distribution of House Prices", fontsize=14)
    plt.xlabel("Price")
    plt.ylabel("Frequency")
    
    plt.savefig("images/price_distribution.png", transparent=True)
    plt.close()


# 3️⃣ Actual vs Predicted (Regression Scatter)
def prediction_plot(y_test, y_pred):
    set_dark_theme()
    
    plt.figure(figsize=(8, 6))
    
    sns.scatterplot(
        x=y_test,
        y=y_pred,
        color="#00FFFF",   # data points
        s=60
    )
    
    # Ideal line (perfect prediction)
    plt.plot(
        [y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        linestyle="--",
        color="#FF00FF"   # neon pink line
    )
    
    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.title("Actual vs Predicted Prices")
    
    plt.savefig("images/prediction.png", transparent=True)
    plt.close()


# 4️⃣ Feature-wise Scatter (MULTI-COLOR BASED ON FEATURE)
def feature_scatter(df):
    set_dark_theme()
    
    features = ['area', 'bedrooms', 'bathrooms', 'age', 'parking']
    
    for feature in features:
        plt.figure(figsize=(8, 5))
        
        sns.scatterplot(
            x=df[feature],
            y=df["price"],
            hue=df[feature],   # color based on feature value
            palette="viridis",
            legend=False
        )
        
        plt.title(f"{feature.capitalize()} vs Price")
        plt.xlabel(feature)
        plt.ylabel("Price")
        
        plt.savefig(f"images/{feature}_vs_price.png", transparent=True)
        plt.close()


# 5️⃣ Pairplot (MULTI-FEATURE RELATION)
def pairplot(df):
    set_dark_theme()
    
    sns.pairplot(
        df,
        corner=True,
        plot_kws={"color": "#00FFFF"}
    )
    
    plt.savefig("images/pairplot.png")
    plt.close()