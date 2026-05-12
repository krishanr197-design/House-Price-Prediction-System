# House-Price-Prediction-System
 ## INTRODUCTION
## Definition
House Price Prediction System is a website made to help people find out how much a home is worth. It lets users look up price info for specific houses in different areas. The information is handled by a computer program that looks at details like the neighbourhood and house size. This system also helps users see if a house fits their budget by comparing different prices and models.
## TECHNOLOGY USED
##  Languages
Python: Python is the main language used for this project. It is very popular because it is easy to read and write. It has many "libraries" (pre-written code) that help with math and building websites. In this project, Python is used for:
•	Writing the math logic that predicts house prices.
•	Connecting the website to the database.
•	Handling user logins and security.
•	Managing how data moves between different pages.

## Frameworks & Technologies
Django: Django is a powerful Python framework used to build the website. It is known as a "batteries-included" framework because it comes with everything needed to build a professional app. In this project, Django is used to:
•	Create the structure of the web pages.
•	Handle the URL links so users can navigate to "Predict" or "Dashboard."
•	Connect the frontend (what you see) with the backend (the logic).

Django REST Framework (API): As seen in api_views.py and serializers.py files, this technology allows your website to talk to other apps. Features:
•	Turns house data into a format (JSON) that mobile apps can understand.
•	Allows for faster data sharing between different parts of the system.

SQLite: This is the database used to store all your information (seen in db.sqlite3 file). Features:
•	It is lightweight and does not need a separate server to run.
•	It stores user details, house features, and price results safely.

HTML & CSS: These are used for the "Frontend" or the look of the website (found in templates folder). Features:
•	HTML: Builds the structure (buttons, text boxes).
•	CSS: Makes the website look good with colors and nice layouts.

Machine Learning Libraries (Scikit-Learn/Pandas): Though not a language, these Python tools are likely used in your predictor app. Features:
•	Pandas: Used to clean and organize house data.
•	Scikit-Learn: Used to build the model that actually guesses the price based on trends.

