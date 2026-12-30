

# Urls.py
"""textutils URL Configuration

The `urlpatterns` list routes URLs to views. For more information please see:
    https://docs.djangoproject.com/en/2.1/topics/http/urls/
Examples:
Function views
    1. Add an import:  from my_app import views
    2. Add a URL to urlpatterns:  path('', views.home, name='home')
Class-based views
    1. Add an import:  from other_app.views import Home
    2. Add a URL to urlpatterns:  path('', Home.as_view(), name='home')
Including another URLconf
    1. Import the include() function: from django.urls import include, path
    2. Add a URL to urlpatterns:  path('blog/', include('blog.urls'))
"""
from django.contrib import admin
from django.urls import path
from . import views

urlpatterns = [
    path('admin/', admin.site.urls),
    path('', views.index, name='index'),
    path('analyze/', views.analyze, name='analyze'),
    path('screening-result/<int:result_id>/', views.screening_result,
        name='screening_result'),
    path('screening-history/', views.screening_history,
        name='screening_history'),
    path(
            'dashboard/',
            views.user_dashboard,
            name='user_dashboard'
        ),
    path('find', views.find, name='find'),
    path('analyze1/', views.analyze1, name='analyze1'),
    path('analyze2', views.analyze2),
    path('analyze3/', views.analyze3),
    path('analyze4/', views.analyze4, name='analyze4'),
    path('video-file/<int:video_id>/', views.video_file, name='video_file'),
    path('login1', views.login1, name='login1'),
    path('output', views.output, name='output'),
    path('registration/', views.registration, name='registration'),
    path('login/', views.login, name='login'),
    path('logout/', views.logout, name='logout'),
    path(
            'admin-screenings/',
            views.admin_screenings,
            name='admin_screenings'
        ),
]
