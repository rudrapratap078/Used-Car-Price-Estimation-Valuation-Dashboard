import pandas as pd
import sqlite3

df = pd.read_csv("cardekho_cleaned.csv")
conn = sqlite3.connect(":memory:")
df.to_sql("cars", conn, index=False, if_exists="replace")

def run(title, query):
    print(f"\n{'='*70}\n{title}\n{'='*70}")
    res = pd.read_sql(query, conn)
    print(res.to_string(index=False))
    return res

# 1. Average price by brand (top 10 by volume)
run("Average Selling Price by Brand (Top 10 by listing volume)", """
    SELECT brand,
           COUNT(*) AS listings,
           ROUND(AVG(selling_price),0) AS avg_price,
           ROUND(AVG(km_driven),0) AS avg_km
    FROM cars
    GROUP BY brand
    ORDER BY listings DESC
    LIMIT 10
""")

# 2. Price depreciation by car age bucket
run("Depreciation: Avg Price by Car Age Bucket", """
    SELECT
        CASE
            WHEN car_age <= 2 THEN '0-2 yrs'
            WHEN car_age <= 5 THEN '3-5 yrs'
            WHEN car_age <= 8 THEN '6-8 yrs'
            WHEN car_age <= 12 THEN '9-12 yrs'
            ELSE '13+ yrs'
        END AS age_bucket,
        COUNT(*) AS listings,
        ROUND(AVG(selling_price),0) AS avg_price
    FROM cars
    GROUP BY age_bucket
    ORDER BY MIN(car_age)
""")

# 3. Fuel type value retention (avg price per year of age -- rough retention proxy)
run("Avg Price by Fuel Type", """
    SELECT fuel, COUNT(*) AS listings, ROUND(AVG(selling_price),0) AS avg_price,
           ROUND(AVG(mileage_kmpl),1) AS avg_mileage_kmpl
    FROM cars
    GROUP BY fuel
    ORDER BY avg_price DESC
""")

# 4. Transmission premium
run("Manual vs Automatic Price Premium", """
    SELECT transmission, COUNT(*) AS listings, ROUND(AVG(selling_price),0) AS avg_price
    FROM cars GROUP BY transmission
""")

# 5. Owner count impact
run("Price by Ownership History", """
    SELECT owner, COUNT(*) AS listings, ROUND(AVG(selling_price),0) AS avg_price
    FROM cars GROUP BY owner
    ORDER BY avg_price DESC
""")

# 6. Year-over-year depreciation % (rough, using avg price by exact age vs age 0)
res = run("Year-by-Year Avg Price (depreciation curve)", """
    SELECT car_age, COUNT(*) AS listings, ROUND(AVG(selling_price),0) AS avg_price
    FROM cars
    WHERE car_age <= 15
    GROUP BY car_age
    ORDER BY car_age
""")
base_price = res.iloc[0]["avg_price"]
res["pct_of_new_avg"] = round(res["avg_price"] / base_price * 100, 1)
print("\n% retained relative to age-0 avg price:")
print(res[["car_age", "avg_price", "pct_of_new_avg"]].to_string(index=False))

# Save key summary tables for the Power BI guide / write-up
run("Seller Type Split", """
    SELECT seller_type, COUNT(*) AS listings, ROUND(AVG(selling_price),0) AS avg_price
    FROM cars GROUP BY seller_type
""")

conn.close()
