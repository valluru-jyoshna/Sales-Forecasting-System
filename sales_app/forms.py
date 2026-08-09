from django import forms
from django.core.exceptions import ValidationError

class CSVUploadForm(forms.Form):
    """Form to handle historical sales CSV file uploads."""
    csv_file = forms.FileField(
        label="Upload Sales CSV File",
        widget=forms.FileInput(attrs={
            'class': 'form-control-file',
            'accept': '.csv'
        })
    )

    def clean_csv_file(self):
        file = self.cleaned_data.get('csv_file')
        if file:
            if not file.name.endswith('.csv'):
                raise ValidationError("Invalid file format. Please upload a valid .csv file.")
            if file.size > 15 * 1024 * 1024: # 15 MB limit
                raise ValidationError("File size exceeds maximum allowed threshold (15 MB).")
        return file


class ForecastRequestForm(forms.Form):
    """Form to select forecast horizon step length."""
    HORIZON_CHOICES = [
        (7, '7 Days Ahead'),
        (14, '14 Days Ahead'),
        (30, '30 Days Ahead (Default)'),
        (60, '60 Days Ahead'),
        (90, '90 Days Ahead'),
    ]
    
    forecast_days = forms.ChoiceField(
        choices=HORIZON_CHOICES,
        initial=30,
        label="Forecast Horizon",
        widget=forms.Select(attrs={'class': 'form-select'})
    )
