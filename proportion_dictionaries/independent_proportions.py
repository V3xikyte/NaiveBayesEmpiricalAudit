
# All proportions in this dictionary are used in model_tests/bernoulli_independent.py

class_proportions = {

    # 5 Features, Discriminatory

    "simple_proportions": {
        "Spam": {
            "Winner": 0.98,
            "Money": 0.55,
            "Free": 0.66,
            "Meeting": 0.03,
            "Drink": 0.05,
            "frequency": 0.4
        },
        "Not Spam": {
            "Winner": 0.02,
            "Money": 0.02,
            "Free": 0.33,
            "Meeting": 0.75,
            "Drink": 0.2,
            "frequency": 0.6
        }
    },

    # Same as simple_proportions, but all feature priors are 0.5, including class priors.

    "simple_inert_proportions": {
        "Spam": {
            "Winner": 0.5,
            "Money": 0.5,
            "Free": 0.5,
            "Meeting": 0.5,
            "Drink": 0.5,
            "frequency": 0.5
        },
        "Not Spam": {
            "Winner": 0.5,
            "Money": 0.5,
            "Free": 0.5,
            "Meeting": 0.5,
            "Drink": 0.5,
            "frequency": 0.5
        }
    },

    # Same as simple_proportions, but there is only 1% Spam.

    "simple_scarce_proportions": {
        "Spam": {
            "Winner": 0.98,
            "Money": 0.55,
            "Free": 0.66,
            "Meeting": 0.03,
            "Drink": 0.05,
            "frequency": 0.01
        },
        "Not Spam": {
            "Winner": 0.02,
            "Money": 0.02,
            "Free": 0.33,
            "Meeting": 0.75,
            "Drink": 0.2,
            "frequency": 0.99
        }
    },

    # | Feature priors are diluted partially, compared to overt_proportions
    # | covert proportions have 21/34 shared features between classes.

    "covert_class_proportions": {
        "Spam": {
            # Strong
            "Notification": 0.78,
            "Confirm": 0.76,
            "Access": 0.74,
            "Request": 0.72,
            "Delivery": 0.70,
            "Account": 0.68,

            # Intermediate
            "Review": 0.63,
            "Document": 0.61,
            "Information": 0.60,
            "Service": 0.58,
            "Support": 0.57,
            "Update": 0.56,
            "Security": 0.55,
            "Payment": 0.54,

            # Ambivalent
            "Please": 0.52,
            "Important": 0.51,
            "Today": 0.50,
            "Available": 0.49,
            "Details": 0.48,
            "Message": 0.47,

            # Overlaps
            "Schedule": 0.38,
            "Office": 0.35,
            "Team": 0.32,
            "Meeting": 0.25,

            # Exclusive
            "Verification": 0.88,
            "Subscription": 0.85,
            "Expiration": 0.83,
            "Authorization": 0.80,

            "frequency": 0.40
        },
        "Not Spam": {
            # Strong
            "Meeting": 0.78,
            "Schedule": 0.76,
            "Project": 0.72,
            "Discussion": 0.70,
            "Office": 0.68,

            # Intermediate
            "Document": 0.63,
            "Review": 0.61,
            "Information": 0.60,
            "Service": 0.58,
            "Support": 0.57,
            "Update": 0.56,
            "Security": 0.55,
            "Payment": 0.54,

            # Ambivalent
            "Please": 0.52,
            "Important": 0.51,
            "Today": 0.50,
            "Available": 0.49,
            "Details": 0.48,
            "Message": 0.47,

            # Uncommon
            "Notification": 0.42,
            "Confirm": 0.40,
            "Access": 0.38,
            "Request": 0.35,

            # Exclusive
            "Coworker": 0.90,
            "Colleague": 0.85,
            "Minutes": 0.88,
            "Reunion": 0.83,

            "frequency": 0.60
        }
    },

    # | Feature priors are relatively stronger compared to covert_proportions
    # | Overt proportions have 8/42 shared features between classes.
    "overt_class_proportions": {
        "Spam": {
            # Strong
            "Winner": 0.98,
            "Prize": 0.94,
            "Claim": 0.91,
            "Congratulations": 0.89,
            "Lottery": 0.93,
            "Cash": 0.82,
            "Urgent": 0.86,
            "Limited": 0.79,

            # Intermediate
            "Money": 0.55,
            "Free": 0.66,
            "Offer": 0.72,
            "Discount": 0.68,
            "Bonus": 0.75,
            "Reward": 0.70,

            # Ambivalent
            "Account": 0.38,
            "Update": 0.42,
            "Information": 0.35,
            "Link": 0.48,
            "Message": 0.30,
            "Contact": 0.32,

            # Exclusive
            "Unclaimed": 0.90,
            "Jackpot": 0.97,
            "WireTransfer": 0.88,
            "VerifyPayment": 0.92,

            "frequency": 0.40
        },
        "Not Spam": {
            # Strong
            "Meeting": 0.75,
            "Schedule": 0.82,
            "Colleague": 0.78,
            "Agenda": 0.84,
            "Project": 0.80,
            "Discussion": 0.77,
            "Assignment": 0.83,
            "Deadline": 0.79,

            # Intermediate
            "Drink": 0.20,
            "Lunch": 0.68,
            "Coffee": 0.71,
            "Family": 0.72,
            "Weekend": 0.65,
            "Reminder": 0.62,

            # Ambivalent
            "Money": 0.02,
            "Free": 0.33,
            "Account": 0.38,
            "Update": 0.42,
            "Information": 0.35,
            "Link": 0.48,
            "Message": 0.30,
            "Contact": 0.32,

            # Exclusive
            "Coworker": 0.91,
            "Minutes": 0.88,
            "Reunion": 0.85,
            "Appointment": 0.90,

            "frequency": 0.60
        }
    },

    # Same as the original covert_proportions, but there is only 1% Spam for the class prior.

    "scarce_covert_class_proportions": {
            "Spam": {
                # Strong
                "Notification": 0.78,
                "Confirm": 0.76,
                "Access": 0.74,
                "Request": 0.72,
                "Delivery": 0.70,
                "Account": 0.68,
    
                # Intermediate
                "Review": 0.63,
                "Document": 0.61,
                "Information": 0.60,
                "Service": 0.58,
                "Support": 0.57,
                "Update": 0.56,
                "Security": 0.55,
                "Payment": 0.54,
    
                # Ambivalent
                "Please": 0.52,
                "Important": 0.51,
                "Today": 0.50,
                "Available": 0.49,
                "Details": 0.48,
                "Message": 0.47,
    
                # Overlaps
                "Schedule": 0.38,
                "Office": 0.35,
                "Team": 0.32,
                "Meeting": 0.25,
    
                # Exclusive
                "Verification": 0.88,
                "Subscription": 0.85,
                "Expiration": 0.83,
                "Authorization": 0.80,
    
                "frequency": 0.01
            },
            "Not Spam": {
                # Strong
                "Meeting": 0.78,
                "Schedule": 0.76,
                "Project": 0.72,
                "Discussion": 0.70,
                "Office": 0.68,
    
                # Intermediate
                "Document": 0.63,
                "Review": 0.61,
                "Information": 0.60,
                "Service": 0.58,
                "Support": 0.57,
                "Update": 0.56,
                "Security": 0.55,
                "Payment": 0.54,
    
                # Ambivalent
                "Please": 0.52,
                "Important": 0.51,
                "Today": 0.50,
                "Available": 0.49,
                "Details": 0.48,
                "Message": 0.47,
    
                # Uncommon
                "Notification": 0.42,
                "Confirm": 0.40,
                "Access": 0.38,
                "Request": 0.35,
    
                # Exclusive
                "Coworker": 0.90,
                "Colleague": 0.85,
                "Minutes": 0.88,
                "Reunion": 0.83,
    
                "frequency": 0.99
            }
        },
}
