import streamlit as st
import pandas as pd
import os
import re

from dotenv import load_dotenv
from groq import Groq

from rag.rag_pipeline import get_rag_context
from PIL import Image
from ultralytics import YOLO


# =========================================================
# 1. LOAD ENVIRONMENT VARIABLES
# =========================================================

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error("❌ GROQ_API_KEY is missing. Please check your .env file.")
    st.stop()


# =========================================================
# 2. GROQ CLIENT
# =========================================================

client = Groq(api_key=api_key)


# =========================================================
# 3. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AI Food & Nutrition Assistant",
    page_icon="🍎",
    layout="centered"
)


# =========================================================
# 4. LOAD FOOD DATASET
# =========================================================

@st.cache_data
def load_data():

    return pd.read_csv(
        "data/food_nutrition.csv"
    )


food_data = load_data()

@st.cache_resource
def load_yolo_model():
    return YOLO("yolo11n.pt")

yolo_model = load_yolo_model()


# =========================================================
# 5. CALCULATE NUTRITION
# =========================================================

def calculate_nutrition(question):

    total_calories = 0
    total_protein = 0
    total_carbs = 0
    total_fat = 0
    total_fiber = 0

    found_foods = []

    question_lower = question.lower()

    # Loop through every food in dataset
    for _, food in food_data.iterrows():

        food_name = str(food["Food"]).lower()

        # Check if food name exists in question
        if food_name in question_lower:

            # Find quantity before food name
            pattern = (
                r"(\d+(?:\.\d+)?)"
                r"\s*(?:x|×)?\s*"
                + re.escape(food_name)
            )

            match = re.search(
                pattern,
                question_lower
            )

            if match:

                quantity = float(
                    match.group(1)
                )

            else:

                quantity = 1

            # Calculate nutrition
            calories = (
                float(food["Calories"])
                * quantity
            )

            protein = (
                float(food["Protein_g"])
                * quantity
            )

            carbs = (
                float(food["Carbs_g"])
                * quantity
            )

            fat = (
                float(food["Fat_g"])
                * quantity
            )

            fiber = (
                float(food["Fiber_g"])
                * quantity
            )

            # Add totals
            total_calories += calories
            total_protein += protein
            total_carbs += carbs
            total_fat += fat
            total_fiber += fiber

            # Store food information
            found_foods.append({

                "food": food["Food"],

                "quantity": quantity,

                "calories": calories,

                "protein": protein,

                "carbs": carbs,

                "fat": fat,

                "fiber": fiber
            })

    return {

        "foods": found_foods,

        "calories": total_calories,

        "protein": total_protein,

        "carbs": total_carbs,

        "fat": total_fat,

        "fiber": total_fiber
    }


# =========================================================
# STEP 10.4 - ADVANCED PERSONALIZED RECOMMENDATIONS
# =========================================================

def get_personalized_recommendations(
    age,
    weight,
    activity,
    goal
):

    recommendations = []


    # -----------------------------------------------------
    # WEIGHT LOSS
    # -----------------------------------------------------

    if goal == "Weight Loss":

        recommendations = [
            "🥚 Eggs - high-quality protein source",
            "🥬 Spinach - nutrient-rich and low calorie",
            "🥕 Carrot - provides fiber",
            "🍎 Apple - fruit with fiber",
            "🥣 Oats - filling whole-grain option",
            "🐟 Fish - protein-rich food"
        ]


    # -----------------------------------------------------
    # WEIGHT GAIN
    # -----------------------------------------------------

    elif goal == "Weight Gain":

        recommendations = [
            "🥜 Almonds - energy and healthy fats",
            "🥛 Milk - protein and calories",
            "🥚 Eggs - protein and nutrients",
            "🥣 Oats - carbohydrates and fiber",
            "🧀 Paneer - protein and energy",
            "🍌 Banana - carbohydrate and energy source"
        ]


    # -----------------------------------------------------
    # MAINTAIN WEIGHT
    # -----------------------------------------------------

    else:

        recommendations = [
            "🍚 Brown Rice - balanced carbohydrate source",
            "🥚 Eggs - protein source",
            "🥬 Spinach - nutrient-rich vegetable",
            "🍎 Fruits - vitamins and fiber",
            "🥛 Milk - protein and nutrients",
            "🐟 Fish - protein and healthy fats"
        ]


    # -----------------------------------------------------
    # ACTIVITY LEVEL
    # -----------------------------------------------------

    if activity in [
        "Very Active",
        "Extremely Active"
    ]:

        recommendations.append(
            "💪 Include adequate protein and carbohydrate-rich foods "
            "to support higher activity."
        )


    elif activity == "Sedentary":

        recommendations.append(
            "🚶 Include vegetables, fruits and fiber-rich foods "
            "and maintain regular physical activity."
        )


    # -----------------------------------------------------
    # AGE-BASED SUGGESTION
    # -----------------------------------------------------

    if age < 18:

        recommendations.append(
            "🥛 Include a variety of nutrient-rich foods "
            "for normal growth and development."
        )

    elif age >= 60:

        recommendations.append(
            "🥗 Focus on nutrient-dense foods and adequate protein."
        )


    return recommendations


# =========================================================
# 6. TITLE
# =========================================================

st.title(
    "🍎 AI Food & Nutrition Assistant"
)

st.write(
    "Ask questions about food, nutrition, "
    "calories and healthy eating."
)


# =========================================================
# 7. USER PROFILE
# =========================================================

st.sidebar.header("👤 Your Profile")

age = st.sidebar.number_input(
    "Age",
    min_value=10,
    max_value=100,
    value=22
)

gender = st.sidebar.selectbox(
    "Gender",
    [
        "Female",
        "Male"
    ]
)

height = st.sidebar.number_input(
    "Height (cm)",
    min_value=100.0,
    max_value=250.0,
    value=165.0
)

weight = st.sidebar.number_input(
    "Weight (kg)",
    min_value=20.0,
    max_value=250.0,
    value=60.0
)

activity = st.sidebar.selectbox(
    "Activity Level",
    [
        "Sedentary",
        "Lightly Active",
        "Moderately Active",
        "Very Active",
        "Extremely Active"
    ]
)

goal = st.sidebar.selectbox(
    "Goal",
    [
        "Maintain Weight",
        "Weight Loss",
        "Weight Gain"
    ]
)

# =========================================================
# PROFILE SUMMARY
# =========================================================

st.sidebar.divider()

st.sidebar.subheader("📋 Profile Summary")

st.sidebar.write(f"**Age:** {age}")
st.sidebar.write(f"**Gender:** {gender}")
st.sidebar.write(f"**Height:** {height} cm")
st.sidebar.write(f"**Weight:** {weight} kg")
st.sidebar.write(f"**Activity:** {activity}")
st.sidebar.write(f"**Goal:** {goal}")

# =========================================================
# PERSONALIZED FOOD SUGGESTIONS
# =========================================================

st.sidebar.divider()

st.sidebar.subheader(
    "🥗 Personalized Food Suggestions"
)

recommendations = get_personalized_recommendations(
    age,
    weight,
    activity,
    goal
)

for food in recommendations:
    st.sidebar.write(food)


# =========================================================
# 8. DISPLAY PROFILE
# =========================================================

st.sidebar.divider()

st.sidebar.subheader("📋 Profile Summary")

st.sidebar.write(
    f"**Age:** {age}"
)

st.sidebar.write(
    f"**Gender:** {gender}"
)

st.sidebar.write(
    f"**Height:** {height} cm"
)

st.sidebar.write(
    f"**Weight:** {weight} kg"
)

st.sidebar.write(
    f"**Activity:** {activity}"
)

st.sidebar.write(
    f"**Goal:** {goal}"
)


# =========================================================
# 9. CHAT HISTORY
# =========================================================

if "messages" not in st.session_state:

    st.session_state.messages = []


# Display previous messages

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )


# =========================================================
# 10. CHAT INPUT
# =========================================================

question = st.chat_input(
    "Ask a nutrition question..."
)


# =========================================================
# 11. PROCESS QUESTION
# =========================================================

if question:

    nutrition_result = calculate_nutrition(
        question
    )

    st.session_state.last_nutrition_result = nutrition_result

    rag_context = get_rag_context(
        question
    )

    with st.chat_message("user"):

        st.markdown(question)

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })


    # -----------------------------------------------------
    # Display user question
    # -----------------------------------------------------

    with st.chat_message("user"):

        st.markdown(question)


    # Save user message

    st.session_state.messages.append({

        "role": "user",

        "content": question
    })


    # =====================================================
    # 12. CREATE NUTRITION CONTEXT
    # =====================================================

    nutrition_context = ""


    # If foods were detected

    if nutrition_result["foods"]:

        nutrition_context = (
            "Foods detected from the user's question:\n\n"
        )

        for item in nutrition_result["foods"]:

            nutrition_context += f"""
Food: {item['food']}
Quantity: {item['quantity']}
Calories: {item['calories']:.1f} kcal
Protein: {item['protein']:.1f} g
Carbohydrates: {item['carbs']:.1f} g
Fat: {item['fat']:.1f} g
Fiber: {item['fiber']:.1f} g

"""


    # =====================================================
    # 13. CALCULATION CONTEXT
    # =====================================================

    calculation_context = ""


    if nutrition_result["foods"]:

        calculation_context = f"""
Total Nutrition:

Calories:
{nutrition_result['calories']:.1f} kcal

Protein:
{nutrition_result['protein']:.1f} g

Carbohydrates:
{nutrition_result['carbs']:.1f} g

Fat:
{nutrition_result['fat']:.1f} g

Fiber:
{nutrition_result['fiber']:.1f} g
"""


    # =====================================================
    # 14. USER PROFILE CONTEXT
    # =====================================================

    profile_context = f"""
User Profile:

Age: {age}
Gender: {gender}
Height: {height} cm
Weight: {weight} kg
Activity Level: {activity}
Goal: {goal}
"""


    # =====================================================
    # 15. AI SYSTEM PROMPT
    # =====================================================

    system_prompt = f"""
You are an AI Food and Nutrition Assistant.

Your job is to provide simple, clear and helpful
information about food and nutrition.

{profile_context}


FOOD INFORMATION:

{nutrition_context}


CALCULATED NUTRITION:

{calculation_context}


RAG KNOWLEDGE:

{rag_context}


IMPORTANT RULES:

1. Use the provided nutrition information when available.

2. Use the calculated nutrition values when available.

3. Do not invent nutrition values when database
   information is available.

4. Clearly mention when nutrition values are estimates.

5. Explain calculations in a simple way.

6. Give practical and easy-to-understand answers.

7. Do not diagnose diseases.

8. Do not prescribe medicines.

9. Do not prescribe supplements.

10. For serious medical conditions, allergies,
    pregnancy or other health concerns, recommend
    consulting a qualified healthcare professional.

11. Keep answers clear and beginner-friendly.
"""


    # =====================================================
    # 16. SEND REQUEST TO GROQ
    # =====================================================

    try:

        response = client.chat.completions.create(

            model="openai/gpt-oss-20b",

            messages=[
                {
                    "role": "system",

                    "content": system_prompt
                },

                *st.session_state.messages
            ],

            temperature=0.3
        )


        # Get AI answer

        answer = (
            response
            .choices[0]
            .message
            .content
        )


    except Exception as e:

        answer = (
            "❌ Sorry, an error occurred:\n\n"
            f"{str(e)}"
        )


    # =====================================================
    # 17. DISPLAY AI RESPONSE
    # =====================================================

    with st.chat_message(
        "assistant"
    ):

        st.markdown(answer)


    # Save AI response

    st.session_state.messages.append({

        "role": "assistant",

        "content": answer
    })

# =========================================================
# STEP 11 - NUTRITION DASHBOARD
# =========================================================

st.divider()

st.subheader("📊 Nutrition Dashboard")


# Check whether nutrition data is available
if "last_nutrition_result" in st.session_state:

    dashboard_data = st.session_state.last_nutrition_result


    # -----------------------------------------------------
    # NUTRITION METRICS
    # -----------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "🔥 Calories",
            f"{dashboard_data['calories']:.1f} kcal"
        )

    with col2:

        st.metric(
            "💪 Protein",
            f"{dashboard_data['protein']:.1f} g"
        )

    with col3:

        st.metric(
            "🍚 Carbs",
            f"{dashboard_data['carbs']:.1f} g"
        )


    col4, col5 = st.columns(2)

    with col4:

        st.metric(
            "🥑 Fat",
            f"{dashboard_data['fat']:.1f} g"
        )

    with col5:

        st.metric(
            "🥬 Fiber",
            f"{dashboard_data['fiber']:.1f} g"
        )


    # -----------------------------------------------------
    # NUTRIENT BAR CHART
    # -----------------------------------------------------

    chart_data = pd.DataFrame({

        "Nutrient": [
            "Protein",
            "Carbohydrates",
            "Fat",
            "Fiber"
        ],

        "Amount": [
            dashboard_data["protein"],
            dashboard_data["carbs"],
            dashboard_data["fat"],
            dashboard_data["fiber"]
        ]
    })


    st.bar_chart(
        chart_data.set_index("Nutrient")
    )


else:

    st.info(
        "Ask a food-related question to see "
        "your nutrition dashboard."
    )

# =========================================================
# STEP 11.4 - FOOD-WISE NUTRITION ANALYSIS
# =========================================================

if "last_nutrition_result" in st.session_state:

    dashboard_data = st.session_state.last_nutrition_result

    # -----------------------------------------------------
    # FOOD-WISE NUTRITION TABLE
    # -----------------------------------------------------

    if dashboard_data["foods"]:

        st.divider()

        st.subheader("🍎 Food-wise Nutrition")

        food_table = pd.DataFrame(
            dashboard_data["foods"]
        )

        food_table = food_table.rename(
            columns={
                "food": "Food",
                "quantity": "Quantity",
                "calories": "Calories (kcal)",
                "protein": "Protein (g)",
                "carbs": "Carbs (g)",
                "fat": "Fat (g)",
                "fiber": "Fiber (g)"
            }
        )

        st.dataframe(
            food_table[
                [
                    "Food",
                    "Quantity",
                    "Calories (kcal)",
                    "Protein (g)",
                    "Carbs (g)",
                    "Fat (g)",
                    "Fiber (g)"
                ]
            ],
            use_container_width=True
        )


        # -------------------------------------------------
        # FOOD-WISE CALORIE CHART
        # -------------------------------------------------

        st.subheader("🔥 Calories by Food")

        calorie_chart = food_table[
            [
                "Food",
                "Calories (kcal)"
            ]
        ]

        st.bar_chart(
            calorie_chart.set_index("Food")
        )
# =========================================================
# STEP 11.5 - DAILY NUTRITION PROGRESS
# =========================================================

if "last_nutrition_result" in st.session_state:

    dashboard_data = st.session_state.last_nutrition_result

    # -----------------------------------------------------
    # DAILY CALORIE TARGET
    # -----------------------------------------------------

    st.divider()

    st.subheader("🎯 Daily Nutrition Progress")

    # Simple calorie targets based on goal
    if goal == "Weight Loss":

        daily_calorie_target = 1800

    elif goal == "Weight Gain":

        daily_calorie_target = 2500

    else:

        daily_calorie_target = 2000


    consumed_calories = dashboard_data["calories"]


    # -----------------------------------------------------
    # CALORIE PROGRESS
    # -----------------------------------------------------

    st.write(
        f"🎯 Daily Target: **{daily_calorie_target} kcal**"
    )

    st.write(
        f"🔥 Consumed: **{consumed_calories:.1f} kcal**"
    )


    progress = (
        consumed_calories / daily_calorie_target
    )


    # Prevent progress bar from exceeding 100%
    progress_value = min(progress, 1.0)


    st.progress(progress_value)


    # -----------------------------------------------------
    # REMAINING CALORIES
    # -----------------------------------------------------

    remaining_calories = (
        daily_calorie_target - consumed_calories
    )


    if remaining_calories > 0:

        st.success(
            f"✅ {remaining_calories:.1f} kcal "
            "remaining for today's target."
        )

    elif remaining_calories == 0:

        st.info(
            "🎯 You have reached your daily calorie target."
        )

    else:

        st.warning(
            f"⚠️ You are {abs(remaining_calories):.1f} kcal "
            "above today's target."
        )


    # -----------------------------------------------------
    # GOAL INFORMATION
    # -----------------------------------------------------

    st.write(
        f"**Current Goal:** {goal}"
    )

# =========================================================
# STEP 12.2 + 12.3 - YOLO FOOD DETECTION + NUTRITION
# =========================================================

st.divider()
st.subheader("🤖 AI Food Detection")

uploaded_image = st.file_uploader(
    "Upload a food image",
    type=["jpg", "jpeg", "png"],
    key="food_image_uploader"
)

if uploaded_image is not None:

    image = Image.open(uploaded_image)

    st.image(
        image,
        caption="Uploaded Food Image",
        use_container_width=True
    )

    if st.button("🔍 Detect Food", key="detect_food_button"):

        with st.spinner("🤖 Detecting food..."):

            results = yolo_model(image)

            # Show YOLO result
            result_image = results[0].plot()

            st.image(
                result_image,
                caption="YOLO Detection Result",
                use_container_width=True
            )

            # Get detected objects
            detected_objects = []

            for box in results[0].boxes:

                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                class_name = results[0].names[class_id]

                detected_objects.append(
                    class_name
                )

            # ==========================================
            # DETECTION RESULT
            # ==========================================

            if detected_objects:

                st.success("✅ Objects detected!")

                for obj in detected_objects:
                    st.write("🍎", obj)

                # ==========================================
                # STEP 12.3 - NUTRITION INFORMATION
                # ==========================================

                st.subheader("🥗 Detected Food Nutrition")

                for box in results[0].boxes:

                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])

                    detected_food = results[0].names[class_id]

                    st.write(
                        f"🔍 Detected: **{detected_food}** "
                        f"(Confidence: {confidence:.2f})"
                    )

                    # Search food in CSV
                    matched_food = food_data[
                        food_data["Food"].str.lower()
                        == detected_food.lower()
                    ]

                    if not matched_food.empty:

                        food = matched_food.iloc[0]

                        col1, col2, col3 = st.columns(3)

                        with col1:
                            st.metric(
                                "🔥 Calories",
                                f"{food['Calories']} kcal"
                            )

                        with col2:
                            st.metric(
                                "💪 Protein",
                                f"{food['Protein_g']} g"
                            )

                        with col3:
                            st.metric(
                                "🍚 Carbs",
                                f"{food['Carbs_g']} g"
                            )

                        col4, col5 = st.columns(2)

                        with col4:
                            st.metric(
                                "🥑 Fat",
                                f"{food['Fat_g']} g"
                            )

                        with col5:
                            st.metric(
                                "🥬 Fiber",
                                f"{food['Fiber_g']} g"
                            )

                    else:

                        st.warning(
                            f"⚠️ Nutrition data for "
                            f"**{detected_food}** is not available "
                            f"in the dataset."
                        )

            else:

                st.warning("⚠️ No objects detected.")